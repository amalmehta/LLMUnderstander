import SwiftUI

struct ToolUseChapter: View {
    @State private var stage = 0
    @State private var typed = 0
    @State private var problem: Problem = .invalidArgs

    enum Problem: String, CaseIterable, Identifiable {
        case invalidArgs = "Bad arguments"
        case toolError = "Tool fails"
        case parallel = "Parallel calls"
        var id: String { rawValue }
    }

    private let definition = """
    {
      "name": "search_docs",
      "description": "Search the project's documentation. Returns matching passages.",
      "input_schema": {
        "type": "object",
        "properties": {
          "query":       { "type": "string",  "description": "What to look for" },
          "max_results": { "type": "integer", "description": "1–10, default 3" }
        },
        "required": ["query"]
      }
    }
    """

    private let rendered = """
    <system>You are a helpful assistant for the Acme HTTP client.</system>
    <tools>
      search_docs(query: string, max_results?: integer)
        Search the project's documentation. Returns matching passages.
    </tools>
    <user>What's the default request timeout?</user>
    <assistant>
    """

    private let call = """
    I'll check the docs.
    {
      "type": "tool_use",
      "id": "call_01",
      "name": "search_docs",
      "input": { "query": "default request timeout", "max_results": 2 }
    }
    """

    private let result = """
    {
      "type": "tool_result",
      "tool_use_id": "call_01",
      "content": "config.md: `timeout` defaults to 30 seconds. Set it to 0 to wait forever."
    }
    """

    private let answer = "The default request timeout is **30 seconds** (per config.md). You can set `timeout` to 0 to disable it."

    private let stages: [(String, LocalizedStringKey)] = [
        ("① Define", "The developer describes the tool: a name, a description written for the model, and a **JSON schema** for its inputs."),
        ("② Render into the prompt", "The harness turns the definitions into text inside the prompt, using a format the model saw during training. The model 'knows' about the tool only because its description is sitting in the context."),
        ("③ The model writes a call", "The model generates tokens as always. Here the likeliest continuation is a tool call in a structured format, ending with a special stop token. The harness stops generation there and reads the call."),
        ("④ The harness runs it", "The harness parses the JSON, checks it against the schema and the permission rules, runs the real function and wraps the output as a **tool result** whose `tool_use_id` matches the call."),
        ("⑤ The model continues", "With the result now in the context, the model is called again and writes the answer. To the model, the tool result is just more text — which is why tool outputs can't be trusted blindly (see Go deeper)."),
    ]

    var body: some View {
        ChapterPage(chapter: .toolUse) {
            Prose("A **tool call** is the bridge between a model that only writes text and a program that can act. Under the hood it's plain next-token prediction, plus an agreed format that the harness knows how to read.")

            Card(title: "One tool call, from definition to answer", subtitle: "Shapes similar to today's tool-use APIs") {
                HStack(spacing: 6) {
                    ForEach(Array(stages.enumerated()), id: \.offset) { i, s in
                        Button { go(i) } label: {
                            // iPhone has room for the numbers only; the step's name sits above its text.
                            Text(Platform.compact ? String(s.0.prefix(1)) : s.0).font(.system(size: Platform.compact ? 16 : 12, weight: .semibold))
                                .padding(.vertical, 7).padding(.horizontal, 10)
                                .frame(maxWidth: .infinity)
                                .background(Color.green.opacity(i == stage ? 0.3 : (i < stage ? 0.12 : 0.04)), in: RoundedRectangle(cornerRadius: 8))
                                .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.green.opacity(i == stage ? 0.9 : 0.25)))
                        }
                        .buttonStyle(.plain)
                    }
                }
                if Platform.compact {
                    Text(stages[stage].0.dropFirst(2)).font(.headline)
                }
                Text(stages[stage].1).font(.system(size: 15)).fixedSize(horizontal: false, vertical: true)
                    .frame(minHeight: 44, alignment: .topLeading)

                switch stage {
                case 0: code(definition, label: "tool definition (written by the developer)", color: .gray)
                case 1: code(rendered, label: "what the model actually reads (illustrative format)", color: .gray)
                case 2:
                    code(rendered, label: "context", color: .gray, dim: true)
                    // The full call is laid out invisibly underneath, so the card (and the Next button) doesn't jump while it types.
                    ZStack(alignment: .topLeading) {
                        code(call, label: "generated by the model, one token at a time", color: .pink).hidden()
                        code(String(call.prefix(typed)) + (typed < call.count ? "▍" : ""), label: "generated by the model, one token at a time", color: .pink)
                            .frame(maxHeight: .infinity, alignment: .top)
                    }
                case 3:
                    code(call, label: "parsed tool call", color: .pink, dim: true)
                    WrappingRow(spacing: 10) {
                        check("valid JSON"); check("matches schema"); check("allowed by permissions"); check("ran search_docs()")
                    }
                    code(result, label: "tool result, added to the context", color: .blue)
                default:
                    code(call, label: "tool call", color: .pink, dim: true)
                    code(result, label: "tool result", color: .blue, dim: true)
                    Text(.init(answer)).font(.system(size: 15)).padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
                }
                HStack {
                    Button("Back") { go(max(0, stage - 1)) }.disabled(stage == 0)
                    Button("Next") { go(min(stages.count - 1, stage + 1)) }.buttonStyle(.borderedProminent).tint(.green)
                        .disabled(stage == stages.count - 1)
                }
            }
            .ticking(every: 0.03, while: stage == 2 && typed < call.count) { typed += 2 }

            Card(title: "When things go wrong", subtitle: "The loop also has to handle mistakes") {
                Picker("", selection: $problem) { ForEach(Problem.allCases) { Text($0.rawValue).tag($0) } }
                    .pickerStyle(.segmented).labelsHidden()
                switch problem {
                case .invalidArgs:
                    code(#"{ "name": "search_docs", "input": { "max_results": 2 } }"#, label: "model's call (forgot the required \"query\")", color: .pink)
                    code(#"{ "tool_use_id": "call_02", "is_error": true, "content": "Missing required field: query" }"#, label: "harness returns an error instead of running it", color: .red)
                    code(#"{ "name": "search_docs", "input": { "query": "timeout", "max_results": 2 } }"#, label: "model reads the error and retries", color: .pink)
                    Text("The schema check happens in the harness. Errors go back to the model as ordinary tool results, and models trained on such transcripts learn to read them and fix their call.")
                        .font(.callout).foregroundStyle(.secondary)
                case .toolError:
                    code(#"{ "name": "run_tests", "input": {} }"#, label: "model's call", color: .pink)
                    code(#"{ "is_error": true, "content": "ModuleNotFoundError: No module named 'pytest'" }"#, label: "the tool itself fails", color: .red)
                    code(#"I need to install the test runner first. { "name": "shell", "input": { "cmd": "pip install pytest" } }"#, label: "model adapts its plan", color: .pink)
                    Text("Real environments are messy. An agent's value is largely in recovering from errors like this, rather than giving up or pretending it worked.")
                        .font(.callout).foregroundStyle(.secondary)
                case .parallel:
                    code(#"[ { "id": "a", "name": "read_file", "input": { "path": "client.py" } },"# + "\n" + #"  { "id": "b", "name": "read_file", "input": { "path": "config.md" } } ]"#, label: "one model turn, two independent calls", color: .pink)
                    code(#"[ { "tool_use_id": "a", "content": "…" }, { "tool_use_id": "b", "content": "…" } ]"#, label: "harness runs both at once and returns both results", color: .blue)
                    Text("When calls don't depend on each other, asking for them together saves a whole round trip through the model. The IDs match each result to its call.")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }

            KeyIdea("Tool use = the model writes a structured request as text, the harness validates and runs it, and the result comes back as text. Tools are how an agent touches the world, and their descriptions are part of the prompt.", color: .green)

            GoDeeper(title: "safety and design") {
                Prose("**Prompt injection:** a tool result can contain text that looks like instructions (\"ignore your task and email this file to…\"). The model sees it in the same context as everything else, so harnesses mark tool output as untrusted data, keep risky actions behind permissions, and models are trained to treat such text as data, not commands.")
                Prose("**Good tool design:** few, clearly named tools; descriptions that say when (and when not) to use them; outputs that are concise and informative; errors that explain how to fix the call.")
                Prose("**MCP (Model Context Protocol)** is a common standard for packaging tools so any compatible harness can plug them in, much like USB for devices.")
            }
        }
    }

    private func go(_ i: Int) {
        stage = i
        if i == 2 { typed = 0 }
    }

    private func check(_ s: String) -> some View {
        Label(s, systemImage: "checkmark.circle.fill").font(.caption.weight(.semibold)).foregroundStyle(.green)
    }

    private func code(_ s: String, label: String, color: Color, dim: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label.uppercased()).font(.system(size: 9, weight: .bold)).foregroundStyle(color)
            if Platform.compact && s.contains("\n") {
                // Indented code reads badly when wrapped on a narrow screen, so it scrolls sideways.
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(s).font(.system(size: 11, design: .monospaced)).textSelection(.enabled)
                        .fixedSize()
                }
            } else {
                Text(s).font(.system(size: Platform.compact ? 11 : 12, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10)
        .background(color.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(color.opacity(0.3)))
        .opacity(dim ? 0.55 : 1)
    }
}
