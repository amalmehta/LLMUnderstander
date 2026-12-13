# File Structure

```
llm understander/
├── README.md                    Front page: screenshots and links
├── llm understander.md          Project brief, assumptions and changelog
├── project.yml                  XcodeGen spec (source of truth for the Xcode project)
├── LLM Understander.xcodeproj   Generated Xcode project
├── LLMUnderstander/             App source
│   ├── App/
│   │   ├── LLMUnderstanderApp.swift   App entry, window, sidebar, menus
│   │   ├── Chapter.swift              The Tour and 21 chapters, their sections, and shared app state (progress, guesses)
│   │   ├── Guesses.swift              The "Guess first" question for each chapter
│   │   ├── SettingsView.swift         Settings window (⌘,): what's stored, reset model or progress
│   │   ├── Feedback.swift             Feedback tab and sheet (opens a GitHub issue)
│   │   └── Snapshotter.swift          --snapshots mode that saves README screenshots (Mac and iPhone); --open on iPhone
│   ├── Engine/                  The learning machinery (no UI)
│   │   ├── Tensor.swift               2-D tensors, reverse-mode autograd, all ops, BLAS matmul
│   │   ├── TinyGPT.swift              The transformer: embeddings, attention, MLP, LayerNorm, tracing
│   │   ├── Optimizers.swift           SGD, Momentum, AdamW, gradient clipping, LR schedule
│   │   ├── Trainer.swift              Background training loop and the observable state the UI shows
│   │   ├── Tokenizer.swift            Character tokenizer and a real BPE trainer
│   │   ├── Corpus.swift               Generated training and validation text
│   │   ├── PreferenceToys.swift       SFT, reward model, RLHF and DPO on a toy 8-answer policy
│   │   ├── AgentToys.swift            Scripted agent run, context-budget model, agent RL (REINFORCE)
│   │   ├── ChatTuning.swift           SFT of the reader's own model on question → answer demonstrations
│   │   ├── Reasoning.swift            GRPO on a toy reasoning policy (thinking length → accuracy)
│   │   ├── Benchmark.swift            40-item word-completion benchmark, exact match and per character
│   │   ├── InferenceMaths.swift       KV-cache work counts, speculative decoding, top-p
│   │   ├── Bandits.swift              Multi-armed bandit strategies, Beta sampling, voting / best-of-n maths
│   │   └── Landscapes.swift           2-D loss surfaces, scaling law, parameter counts, number formatting
│   ├── UI/
│   │   ├── Components.swift           Page layout, cards, heatmaps, probability bars, banners, the guess card
│   │   └── Platform.swift             Mac/iPhone differences in one place: colours, button styles, stacks that turn vertical on iPhone
│   ├── Tour/
│   │   ├── TourView.swift             The scroll-driven Tour: 15 steps, captions, pinned stage
│   │   └── TourStage.swift            The 15 animated scenes, using the reader's own model
│   └── Chapters/                One file per chapter, in reading order
│       ├── BigPictureChapter.swift
│       ├── TokensChapter.swift
│       ├── EmbeddingsChapter.swift
│       ├── AttentionChapter.swift
│       ├── BlockChapter.swift
│       ├── NextTokenChapter.swift
│       ├── BackpropChapter.swift
│       ├── OptimizerChapter.swift
│       ├── TrainingLoopChapter.swift
│       ├── PretrainingChapter.swift
│       ├── SFTChapter.swift
│       ├── PreferencesChapter.swift
│       ├── ReasoningChapter.swift
│       ├── EvalsChapter.swift
│       ├── PipelineChapter.swift
│       ├── InferenceChapter.swift
│       ├── AgentLoopChapter.swift     (also the shared transcript bubble and loop diagram)
│       ├── HarnessChapter.swift
│       ├── ToolUseChapter.swift
│       ├── AgentTrainingChapter.swift
│       └── WorkflowsChapter.swift
│   └── Assets.xcassets/         App icon (generated: causal-attention triangle; a full-bleed 1024 px copy for iPhone)
├── Tests/
│   ├── EngineTests.swift        Gradient checks and behaviour tests for the engine
│   └── Fixtures/first-losses.json  First ten training losses; both engines must reproduce them
├── UITests/
│   └── AppUITests.swift         Launches the app and clicks through every chapter
├── UITests iOS/
│   └── PhoneUITests.swift       The iPhone app: every chapter from the list, the Tour, a guess, Settings
├── web/                         The website version (same Tour and 21 chapters)
│   ├── index.html                 Page shell (fonts, title)
│   ├── vite.config.ts             Builds everything into one HTML file
│   ├── scripts/make-artifact.mjs  Turns the build into an Artifact page
│   ├── src/
│   │   ├── main.tsx, app.tsx      Entry point; sidebar, phone drawer, chapter routing (#chapter-id), feedback, settings, opening
│   │   ├── progress.ts            Chapters read, guesses, last chapter (local storage)
│   │   ├── guesses.ts             The "Guess first" questions (same as Guesses.swift)
│   │   ├── chapters.ts            The 18 chapters and their sections
│   │   ├── styles.css             Design tokens (light and dark) and all styles
│   │   ├── engine/                The Swift engine, ported to TypeScript
│   │   │   ├── tensor.ts            Autograd tensor, ops, seeded RNG
│   │   │   ├── model.ts             Corpus, tokenizers (char + BPE), TinyGPT, optimizers, LR schedule
│   │   │   ├── run.ts               The training loop itself (no UI): steps, checkpoints, save/resume state
│   │   │   ├── train.worker.ts      Runs the training loop in a Web Worker
│   │   │   ├── trainer.ts           The page's view of training; falls back to time slices without a worker
│   │   │   ├── benchmark.ts, chatTuning.ts, reasoning.ts, inference.ts   Same as their Swift namesakes
│   │   │   ├── toys.ts              SFT / reward model / RLHF / DPO toy, loss landscapes, scaling law
│   │   │   └── agents.ts            Agent run script, context budget, agent RL, bandits, voting maths
│   │   ├── ui/kit.tsx, ui/charts.tsx  Shared components and SVG charts
│   │   └── chapters/              One file per chapter
│   └── tests/engine.test.ts       Engine tests (Vitest)
├── scripts/
│   ├── release-mac-app.sh       Signed, notarized universal build; --publish makes a GitHub Release
│   ├── take-screenshots.sh      Retakes docs/screenshots from a fresh build
│   └── take-ios-screenshots.sh  Retakes docs/screenshots/iPhone in the iOS Simulator
├── .github/workflows/
│   ├── ci.yml                   Website and engine tests, and an iPhone build, on every push and pull request
│   └── pages.yml                Tests, builds and deploys the website to GitHub Pages
└── docs/
    ├── INSTRUCTIONS.md          Setup, run, use
    ├── FILE-STRUCTURE.md        This file
    ├── SYSTEM-DESIGN.md         Architecture, data, decisions, threat model, limits
    ├── PROMPTS.md               Every prompt, by session
    └── screenshots/             One PNG per chapter; iPhone/ has the same for the iPhone app
```

`build/` (Xcode derived data) is created by builds and is not committed.
