import { describe, expect, it } from "vitest";
import {
  createHarness,
  INTERRUPTED_TOOL_RESULT,
  type HarnessEvent,
  type InferenceClient,
  type InferenceEvent,
  type InferenceRequest,
  type Message,
  type RunOptions,
  type Tool,
  type ToolCall,
  type ToolResult,
} from "../src/index.js";

const USER: Message[] = [{ content: "hi", role: "user" }];

function callEvent(...names: string[]): InferenceEvent {
  return {
    toolCalls: names.map((name, index) => ({
      function: { arguments: "{}", name },
      id: `call_${index}`,
    })),
    type: "tool_calls",
  };
}

// a client that plays one scripted turn per request and records what it was sent
function scriptedClient(turns: Array<InferenceEvent[] | Error>) {
  const requests: InferenceRequest[] = [];
  const client: InferenceClient = {
    async *stream(request) {
      requests.push({ ...request, messages: [...request.messages] });

      const turn = turns[requests.length - 1] ?? [];

      if (turn instanceof Error) throw turn;

      yield* turn;
    },
  };

  return { client, requests };
}

function tool(
  name: string,
  execute: Tool["execute"] = async () => ({ content: `${name} ran` }),
): Tool {
  return { definition: { function: { name }, type: "function" }, execute };
}

async function collect(
  client: InferenceClient,
  tools: Tool[] = [],
  options?: RunOptions,
  signal?: AbortSignal,
): Promise<HarnessEvent[]> {
  const events: HarnessEvent[] = [];

  for await (const event of createHarness(client).run(USER, tools, signal, options))
    events.push(event);

  return events;
}

function types(events: HarnessEvent[]): string[] {
  return events.map((event) => event.type);
}

function last(events: HarnessEvent[]): HarnessEvent {
  return events[events.length - 1];
}

function results(events: HarnessEvent[]) {
  return events.filter((event) => event.type === "tool_result");
}

describe("createHarness", () => {
  it("ends after a turn without tool calls", async () => {
    const { client, requests } = scriptedClient([
      [
        { delta: "think", type: "reasoning" },
        { delta: "Hel", type: "text" },
        { delta: "lo", type: "text" },
      ],
    ]);
    const events = await collect(client);

    expect(types(events)).toEqual(["turn_start", "reasoning", "text", "text", "message", "done"]);
    expect(events[4]).toMatchObject({ content: "Hello", final: true, reasoning: "think" });
    expect(last(events)).toMatchObject({ reason: "complete" });
    expect(requests[0].tools).toBeUndefined();
  });

  it("runs the called tool and sends its result with the next request", async () => {
    const { client, requests } = scriptedClient([
      [{ delta: "let me look", type: "text" }, callEvent("read")],
      [{ delta: "done", type: "text" }],
    ]);
    const events = await collect(client, [tool("read")]);

    expect(types(events)).toEqual([
      "turn_start",
      "text",
      "tool_call_delta",
      "message",
      "tool_call",
      "tool_result",
      "turn_end",
      "turn_start",
      "text",
      "message",
      "turn_end",
      "done",
    ]);
    expect(events[3]).toMatchObject({
      final: false,
      toolCalls: [{ id: "call_0", type: "function" }],
    });
    expect(requests[1].messages.slice(1)).toEqual([
      {
        content: "let me look",
        reasoning_content: undefined,
        role: "assistant",
        tool_calls: [
          { function: { arguments: "{}", name: "read" }, id: "call_0", type: "function" },
        ],
      },
      { content: "read ran", role: "tool", tool_call_id: "call_0" },
    ]);
    expect(requests[0].tools).toEqual([{ function: { name: "read" }, type: "function" }]);
  });

  it("runs host-supplied initial tool calls before model tool selection", async () => {
    const call: ToolCall = {
      function: { arguments: JSON.stringify({ task: "inspect the repository" }), name: "agent_runtime_run_task" },
      id: "route_1",
      type: "function",
    };
    const { client, requests } = scriptedClient([[{ delta: "Task completed", type: "text" }]]);
    let receivedCall: ToolCall | undefined;
    const events = await collect(client, [tool("agent_runtime_run_task", async (toolCall) => {
      receivedCall = toolCall;
      return { content: "repository inspected" };
    })], { initialToolCalls: [call] });

    expect(receivedCall).toEqual(call);
    expect(requests).toHaveLength(1);
    expect(requests[0].messages.slice(1)).toEqual([
      { content: undefined, reasoning_content: undefined, role: "assistant", tool_calls: [call] },
      { content: "repository inspected", role: "tool", tool_call_id: "route_1" },
    ]);
    expect(types(events).slice(0, 6)).toEqual([
      "turn_start", "tool_call_delta", "message", "tool_call", "tool_result", "turn_end",
    ]);
    expect(last(events)).toMatchObject({ reason: "complete" });
  });

  it("stops when the model repeats an initial routed tool", async () => {
    const call: ToolCall = {
      function: { arguments: JSON.stringify({ task: "inspect the repository" }), name: "agent_runtime_run_task" },
      id: "route_1",
      type: "function",
    };
    const { client, requests } = scriptedClient([
      [callEvent("agent_runtime_run_task", "write")],
    ]);
    let executions = 0;
    let writeExecutions = 0;
    const events = await collect(client, [
      tool("agent_runtime_run_task", async () => {
        executions++;
        return { content: "repository inspected" };
      }),
      tool("write", async () => {
        writeExecutions++;
        return { content: "write ran" };
      }),
    ], { initialToolCalls: [call] });

    expect(executions).toBe(1);
    expect(writeExecutions).toBe(0);
    expect(requests).toHaveLength(1);
    expect(requests[0].tools).toEqual([]);
    expect(results(events).map((event) => event.result)).toEqual([
      { content: "repository inspected" },
      {
        content: "Error: Tool agent_runtime_run_task was already executed as an initial routed action and cannot be called again in this run.",
        isError: true,
      },
      {
        content: "Error: Tool write was not executed because the initial routed action had already completed.",
        isError: true,
      },
    ]);
    expect(events.filter((event) => event.type === "message").at(-1)).toMatchObject({
      content: "A tool was requested after the initial routed action had already run. Stopping to avoid additional side effects.",
      final: true,
    });
    expect(last(events)).toMatchObject({ reason: "complete" });
  });

  it("blocks every model tool call after the initial routed action", async () => {
    const call: ToolCall = {
      function: { arguments: JSON.stringify({ task: "inspect the repository" }), name: "agent_runtime_run_task" },
      id: "route_1",
      type: "function",
    };
    const { client, requests } = scriptedClient([[callEvent("write")]]);
    let writeExecutions = 0;
    const events = await collect(client, [
      tool("agent_runtime_run_task", async () => ({ content: "repository inspected" })),
      tool("write", async () => {
        writeExecutions++;
        return { content: "write ran" };
      }),
    ], { initialToolCalls: [call] });

    expect(writeExecutions).toBe(0);
    expect(requests).toHaveLength(1);
    expect(requests[0].tools).toEqual([]);
    expect(results(events).map((event) => event.result)).toEqual([
      { content: "repository inspected" },
      {
        content: "Error: Tool write was not executed because the initial routed action had already completed.",
        isError: true,
      },
    ]);
    expect(events.filter((event) => event.type === "message").at(-1)).toMatchObject({
      content: "A tool was requested after the initial routed action had already run. Stopping to avoid additional side effects.",
      final: true,
    });
    expect(last(events)).toMatchObject({ reason: "complete" });
  });

  it("does not repeat initial tool calls after continuing at the turn limit", async () => {
    const call: ToolCall = {
      function: { arguments: JSON.stringify({ task: "inspect the repository" }), name: "agent_runtime_run_task" },
      id: "route_1",
      type: "function",
    };
    const { client, requests } = scriptedClient([
      [callEvent("finish")],
      [{ delta: "continued", type: "text" }],
    ]);
    let executions = 0;
    const events = await collect(client, [
      tool("agent_runtime_run_task", async () => {
        executions++;
        return { content: "repository inspected" };
      }),
      tool("finish"),
    ], {
      initialToolCalls: [call],
      maxTurns: 1,
      onTurnLimit: async () => executions === 1,
    });

    expect(executions).toBe(1);
    expect(requests).toHaveLength(2);
    expect(last(events)).toMatchObject({ reason: "complete" });
  });

  it("sends a result's media parts after its text", async () => {
    const image = { image_url: { url: "data:image/png;base64,AAAA" }, type: "image_url" } as const;
    const { client, requests } = scriptedClient([[callEvent("shot")], []]);

    await collect(client, [tool("shot", async () => ({ content: "saved", parts: [image] }))]);

    expect(requests[1].messages[2]).toEqual({
      content: [{ text: "saved", type: "text" }, image],
      role: "tool",
      tool_call_id: "call_0",
    });
  });

  it("reports an unknown tool and a tool that throws to the model", async () => {
    const { client } = scriptedClient([[callEvent("missing", "broken")], []]);
    const events = await collect(client, [
      tool("broken", async () => {
        throw new Error("boom");
      }),
    ]);

    expect(results(events).map((event) => event.result)).toEqual([
      { content: "Error: Unknown tool: missing", isError: true },
      { content: "Error: boom", isError: true },
    ]);
    expect(last(events)).toMatchObject({
      timings: {
        agentic: { toolCalls: [{ success: false }, { success: false }], toolCallsCount: 2 },
      },
    });
  });

  it("times each call by its id with its wall-clock start and end", async () => {
    const { client } = scriptedClient([[callEvent("first", "second")], []]);
    const before = Date.now();
    const events = await collect(client, [tool("first"), tool("second")]);
    const toolCalls = (last(events) as { timings: { agentic: { toolCalls: unknown[] } } }).timings
      .agentic.toolCalls as Array<{ id: string; startedAt: number; endedAt: number }>;

    expect(toolCalls.map((timing) => timing.id)).toEqual(["call_0", "call_1"]);

    for (const timing of toolCalls) {
      expect(timing.startedAt).toBeGreaterThanOrEqual(before);
      expect(timing.endedAt).toBeGreaterThanOrEqual(timing.startedAt);
    }

    expect(toolCalls[1].startedAt).toBeGreaterThanOrEqual(toolCalls[0].endedAt);
  });

  it("emits a streaming tool's updates before its result", async () => {
    const { client } = scriptedClient([[callEvent("shell")], []]);
    const events = await collect(client, [
      tool("shell", async (_call, { update }) => {
        update("");
        await Promise.resolve();
        update("a");
        update("ab");

        return { content: "ab" };
      }),
    ]);
    const updates = events.filter((event) => event.type === "tool_update");

    // "a" was replaced before the consumer asked for it
    expect(updates.map((event) => event.content)).toEqual(["", "ab"]);
    expect(types(events).indexOf("tool_result")).toBeGreaterThan(
      types(events).lastIndexOf("tool_update"),
    );
  });

  it("uses the duration a tool reports", async () => {
    const { client } = scriptedClient([[callEvent("slow")], []]);
    const events = await collect(client, [
      tool("slow", async () => ({ content: "", durationMs: 1234 })),
    ]);

    expect(last(events)).toMatchObject({ timings: { agentic: { toolsMs: 1234 } } });
  });

  it("ends without a result when a tool rejects with an AbortError", async () => {
    const { client, requests } = scriptedClient([[callEvent("gated")], []]);
    const events = await collect(client, [
      tool("gated", async () => {
        throw new DOMException("Operation was aborted", "AbortError");
      }),
    ]);

    expect(results(events)).toEqual([]);
    expect(last(events)).toMatchObject({ reason: "aborted" });
    expect(requests).toHaveLength(1);
  });

  it("keeps the partial output when the signal aborts mid-stream", async () => {
    const controller = new AbortController();
    const client: InferenceClient = {
      async *stream() {
        yield { delta: "par", type: "text" };
        controller.abort();
        throw new DOMException("Operation was aborted", "AbortError");
      },
    };
    const events = await collect(client, [], undefined, controller.signal);

    expect(types(events)).toEqual(["turn_start", "text", "message", "done"]);
    expect(events[2]).toMatchObject({ content: "par", final: true });
    expect(last(events)).toMatchObject({ reason: "aborted" });
  });

  it("ends with an error event when the stream fails", async () => {
    const { client } = scriptedClient([new Error("HTTP 500")]);
    const events = await collect(client);

    expect(types(events)).toEqual(["turn_start", "message", "error"]);
    expect(last(events)).toMatchObject({ error: { message: "HTTP 500" } });
  });

  it("keeps the tool calls of the turn it is interrupted after, and runs none", async () => {
    const { client, requests } = scriptedClient([[callEvent("read")], []]);
    const events = await collect(client, [tool("read")], { interrupted: () => true });

    expect(types(events)).toEqual(["turn_start", "tool_call_delta", "message", "done"]);
    expect(events[2]).toMatchObject({ final: true, toolCalls: [{ id: "call_0" }] });
    expect(last(events)).toMatchObject({ reason: "interrupted" });
    expect(requests).toHaveLength(1);
  });

  it("skips the tool calls left when it is interrupted between two", async () => {
    let interrupted = false;

    const { client, requests } = scriptedClient([[callEvent("first", "second", "third")], []]);
    const events = await collect(
      client,
      [
        tool("first", async (): Promise<ToolResult> => {
          interrupted = true;

          return { content: "first ran" };
        }),
        tool("second"),
        tool("third"),
      ],
      { interrupted: () => interrupted },
    );

    expect(results(events).map((event) => [event.result.content, event.skipped])).toEqual([
      ["first ran", false],
      [INTERRUPTED_TOOL_RESULT, true],
      [INTERRUPTED_TOOL_RESULT, true],
    ]);
    expect(last(events)).toMatchObject({ reason: "interrupted" });
    expect(requests).toHaveLength(1);
  });

  it("asks at the turn limit and starts the turn count again when it goes on", async () => {
    const answers = [true, false];
    const { client } = scriptedClient([[callEvent("read")], [callEvent("read")], []]);
    const events = await collect(client, [tool("read")], {
      maxTurns: 1,
      onTurnLimit: async () => answers.shift() ?? false,
    });
    const turns = events.filter((event) => event.type === "turn_start");

    expect(turns.map((event) => event.turn)).toEqual([1, 1]);
    expect(last(events)).toMatchObject({ reason: "turn_limit" });
  });

  it("adds up the timings of every turn", async () => {
    const timings = (n: number): InferenceEvent => ({
      timings: { cache_n: 1, predicted_ms: n, predicted_n: n, prompt_ms: n, prompt_n: n },
      type: "timings",
    });
    const { client } = scriptedClient([[timings(10), callEvent("read")], [timings(5)]]);
    const events = await collect(client, [tool("read")]);
    const live = events
      .filter((event) => event.type === "timings")
      .map((event) => event.llm?.predicted_n);

    expect(live).toEqual([10, 15]);
    expect(last(events)).toMatchObject({
      timings: {
        agentic: {
          llm: { predicted_ms: 15, predicted_n: 15, prompt_ms: 15, prompt_n: 15 },
          perTurn: [{ turn: 1 }, { turn: 2 }],
          toolCallsCount: 1,
          turns: 2,
        },
        cache_n: 1,
        predicted_n: 5,
      },
    });
  });

  it("reports the last request's timings alone when no tool ran", async () => {
    const { client } = scriptedClient([[{ timings: { predicted_n: 3 }, type: "timings" }]]);
    const events = await collect(client);

    expect(types(events)).toEqual(["turn_start", "timings", "message", "turn_end", "done"]);
    expect(last(events)).toEqual({ reason: "complete", timings: { predicted_n: 3 }, type: "done" });
  });
});


  it("ends a terminal host-routed task without another model request", async () => {
    const call: ToolCall = {
      function: { arguments: JSON.stringify({ task: "Read README.md" }), name: "agent_runtime_run_task" },
      id: "route_1",
      type: "function",
    };
    const { client, requests } = scriptedClient([]);
    const events = await collect(client, [
      tool("agent_runtime_run_task", async () => ({
        content: "Agent Runtime status: NO_ACTION",
        finalContent: "Task not executed; no verified result.",
        isError: true,
        terminal: true,
      })),
    ], { initialToolCalls: [call] });

    expect(requests).toHaveLength(0);
    expect(results(events).map((event) => event.result.content)).toEqual([
      "Agent Runtime status: NO_ACTION",
    ]);
    expect(events.filter((event) => event.type === "message").at(-1)).toMatchObject({
      content: "Task not executed; no verified result.",
      final: true,
    });
    expect(last(events)).toMatchObject({ reason: "complete" });
  });
