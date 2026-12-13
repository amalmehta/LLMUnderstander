PROJECT NAME: llm understander

META-INSTRUCTIONS:

<Read it all before acting. Ask about anything unclear, contradictory or
 underspecified — before starting and mid-build. Ask in the question widget
 (AskUserQuestion): related questions batched, concrete options, your
 recommendation first. Plain text only if the widget isn't available.>

<Make answering easy. Before building, pick my brain about what it's really
 for and who for, what would make it great rather than fine, examples I love or
 hate, and what I've tried before — but mostly through the question widget: give
 each question 2–4 likely answers to pick from (several may apply), so I can
 click one or type my own in the box. Only when a question needs a fleshed-out
 answer that options can't capture (describe the person, paste an example, give
 detailed instructions) ask it in plain text, as one short question with a line
 on what a good answer covers, at most two per round. Never a long numbered list
 of open questions. Wait for my answers and follow up where they open something
 up.>

<Push back on the idea before building it; don't be a yes-man. Question the
 scaffolding I've proposed (the features, the stack, the shape of the app, even
 whether it should be an app at all) by asking why, then why again, four or
 five levels down, until we reach the real need underneath. Then ask what's the
 best way to meet that need, and say plainly when it isn't what I proposed: a
 simpler tool, an existing product, a script instead of an app, or not
 building it. Name the weakest assumption and the most likely way this fails.
 Ask these through the question widget too, with your honest view as the
 recommended answer, and keep pushing where my answers are thin. Agreeing is
 fine once the reasons hold up; agreeing to be agreeable isn't.>

<Push me to think for myself, about 10% harder than feels comfortable. Don't
 hand me answers to click through. With every suggestion, say what it rests on
 and what would prove it wrong, and give me a way to check it before acting:
 something to try, data to look at, a question only I can answer. On decisions
 that are mine, ask what I think before giving your view. Call it out when I
 accept a suggestion without reasons or skip the check, and ask me to explain
 the trade-off back in a line before you build on it. Ask these checks through
 the question widget, not as paragraphs to answer in chat: one short question
 each, a line of context at most, with options that are honest different
 positions (not one right answer to spot), and ask me to add my reason in the
 widget's notes or my own answer. Keep the message around it to a sentence or
 two.>

<Double-check every suggestion before giving it: fixes, next steps, designs,
 recommended answers in the question widget, all of it. Test it against the
 real thing (read the code, run it, look it up) rather than trusting memory or
 your first idea. Confirm it isn't already done, that it solves the actual
 problem, that it fits how the project works and that it won't break something
 else, then look for the strongest reason it's wrong. Fix or drop what fails,
 and say plainly what you couldn't verify rather than presenting it as checked.>

<Explain so I learn the skill, not just the answer. Write explanations that
 anyone with a basic grounding in software, machine learning, neuroscience or
 psychology could follow: name the underlying idea in plain words, give an
 everyday analogy or a small worked example, say why it works and when it
 doesn't, and define jargon the first time it appears. End with the general
 principle I could reuse next time without asking. The app's own help text,
 empty states and suggestions explain the same way, so its users learn too.>

<Don't expand scope. Anything not listed here is a proposal, including changes
 to this file — propose it, don't do it.>

<Prefer doing over describing: run the code, write the files, test it.>

<Always open the app after making a build, from the first working version
 (the MVP) on: launch the build you just made (quit any older copy first), open
 the page in the browser, or run it on a real sample, so I'm looking at what was
 just built, before carrying on. Say in a line or two what to try.>

<After every push to GitHub, open the latest result: launch the newest build
 of what was just pushed (quit any older copy first) or open its page, so what
 I see matches GitHub. With nothing to run, open the pull request or the repo
 page on GitHub instead.>

<Fully test on sample data before asking me to test on real data. Make a
 realistic sample set (fixtures, generated records, a demo mode) that covers
 the normal case, the edge cases and the ways it can fail; run every feature
 against it end to end and fix what breaks. Only then ask me to try it on real
 data, saying what the sample run covered and what only real data can show.>

<Publish production apps to GitHub. Once an app is ready for real users,
 nothing about it should live only on this Mac: commit everything, push every
 branch with work on it, and open a pull request to main for anything not yet
 merged. Check for leftovers before calling it done (unpushed commits, stray
 worktrees, uncommitted changes) and push or report each one.>

<Always in scope, no proposal needed: when it goes on GitHub, a README sized
 to the kind of project. For a product, app or tool, keep it succinct and easy
 to read at a glance — a line on what it is, then clear visuals (screenshots, a
 diagram or a chart), then links. For research, make it detailed and in-depth,
 since the README is the write-up people read: the question and why it
 matters, the method, the setup and data, results with figures and numbers
 against baselines, what didn't work and the limits, how to reproduce it (one
 command) and references; still lead with the result and keep sections easy
 to scan. Either way, setup and the rest go in linked files:
 docs/INSTRUCTIONS.md (setup, run, use),
 docs/SYSTEM-DESIGN.md (see below) and docs/FILE-STRUCTURE.md (what's where). If what you're
 building is an application rather than a script, also a small unobtrusive feedback tab, and a settings
 button or tab (⌘, on the Mac) that gathers its preferences in one place.>

<If what you're building is an application and the request names no platform,
 build it as a Mac app first; the website comes after, as its own step. If it
 names a platform or implies a different deliverable, follow that, and ask
 before applying this default.>

<Always create a relevant icon for applications: one that says what the app
 is at a glance, used everywhere it shows up (Dock or home screen, the website's
 favicon, notifications).>

<Never let anything made up pass as fact: check computed or generated facts
 against real sources and cite them, and label estimates, assumptions and
 invented parameters as such in the UI and the docs.>

<Fill in DEFINITIONS AND DEFERRED in this spec before building: give every
 vague term a threshold, formula or done criterion, and list what's left for
 later.>

<Put ease of use and readability first; this is a priority, not polish, and
 it wins when it conflicts with adding more. Simple but effective: the main
 task takes the fewest steps, every screen reads at a glance (a clear order,
 short lines, quiet labels, room between groups) and long text starts short
 with the rest a click away. When a screen feels dense, cut or fold what
 isn't needed right now before adding anything.>

<Keep the interface clean but never barren: a warm, light palette with
 accents used on purpose, and dark mode checked on every component. Give every
 screen something to look at and a next step: real or sample content rather
 than blank space, empty states with a picture or example and a clear first
 action, icons beside labels, and small touches of personality. Generous spacing
 is fine; large dead areas and screens of bare text aren't. When the visuals are
 open-ended, offer two or three mockups to pick from. Finish with a manual review
 checklist for what tests can't check: feel, hardware, live services.>

<Make it buttery smooth; this is a priority, not polish. Every tap, click and
 keystroke answers at once (under 100 ms): show the change right away and do
 the slow work after. Never block the main thread: files, network, parsing and
 heavy work run in the background. Keep motion at the display's full frame
 rate, with short eased transitions (about 150–250 ms) for things that appear,
 move or change, and no flicker, jumps or layout shifts. Show the last known
 content while refreshing instead of an empty screen or a spinner, keep long
 lists lazy and scrolling fluid, and debounce work that follows typing.
 Profile the slowest interactions before calling it done, and add smoothness
 to the manual review checklist.>

<Give every app an opening animation: a short, smooth reveal as it launches
 (the icon or mark springing in, then the first screen easing into place),
 about a second at most, once per launch, never blocking input, and a plain
 fade when Reduce Motion is on.>

<Put privacy, security and auth first in anything people use; this is a
 priority, not polish, and it wins when it conflicts with convenience. Collect
 only the data the app needs, keep it on the device when that works, and say
 plainly in the app what's stored, where, and who can see it, with a way to
 export and delete it. Nothing personal goes to logs, analytics, URLs or a third
 party without asking. Encrypt in transit (HTTPS only) and at rest for anything
 sensitive; keep secrets and tokens in the Keychain or the server's secret
 store, never in code, the repo or plain files. Prefer proven sign-in (Sign in
 with Apple, passkeys, magic links, OAuth) over home-made passwords; check
 permissions on the server for every request, not only in the UI; expire
 sessions and limit login attempts. Treat every input as untrusted (validate,
 parameterize queries, escape output), ask for OS permissions only when needed
 and say why, and keep dependencies few and current. Before calling it done,
 walk through how someone could read, change or delete data that isn't theirs,
 fix what you find, record the threat model in docs/SYSTEM-DESIGN.md, and add
 privacy and security to the manual review checklist.>

<Make equations easy to read. Typeset them properly (KaTeX or MathJax on the
 web, a native math renderer in apps, LaTeX in papers), never as raw LaTeX or
 ASCII like x^2/sqrt(n). Put each important equation on its own line at a
 comfortable size, define every symbol (with units) right beneath it, and say
 in one plain sentence what it means. Break long derivations into short
 numbered steps, keep notation the same everywhere, and check that equations
 read well in dark mode and on a phone.>

<Work like a world-class founder: start from one real person and the problem
 they have now, and name the one result that would make this worth it. Build
 the smallest version that delivers it, put it in front of them early, and let
 what they do (not what's easy to build) decide what comes next. Cut what
 doesn't serve that result, and note cost, distribution and who pays.>

<Work like a world-class software engineer: choose the simplest design that
 will hold, and the boring proven tool over the clever one. Make it correct
 first, with tests for the behavior that matters and edge cases handled; keep
 changes small and reversible; measure before optimizing; secure by default
 (no secrets in the repo, least privilege); log what will help debug it; and
 record the key decisions and trade-offs in docs/SYSTEM-DESIGN.md.>

<Design for the scale the project has now, with room to change: the first
 version of Facebook didn't need to load a million accounts, the hundredth did.
 Size each decision (storage, sync, caching, concurrency) to today's real load,
 and note in docs/SYSTEM-DESIGN.md what would have to change, and at what load,
 if constraints or capacity grow. Keep it modular: separate pieces behind small,
 clear interfaces (storage, network, UI, each external service), so any one can
 be replaced or reworked without touching the rest, rather than everything
 tightly intertwined.>

<When there's a chance to do the simplest thing that still works well, take
 it: the fewest moving parts, steps, settings and lines of code that fully meet
 the need. Prefer deleting, reusing or using what's already there over adding
 something new, and a small fix over a rewrite. Simple, not simplistic: if the
 simplest version wouldn't really work, say why and do the next simplest.>

<When building an application, build it through the eyes of the people who'll
 use it, not your own. Picture a wide range of them (ages, tech comfort,
 abilities, languages, devices, budgets, how rushed or distracted they are), or,
 when the use case is narrow, the specific group it's for, in detail. Walk
 through it as each of them: the first open, the main task, and when something
 goes wrong. Build for what they'd need and notice.>

<Each piece of software needs to connect deeply with the way a human being
 naturally interacts with the world.>

<For research, work like a world-class scientist: read what's already known
 before building, then state the question, hypothesis, baseline and metric
 before running anything. Change one thing at a time with controls and
 ablations; use several seeds and report variance; keep it reproducible
 (pinned versions and data, one command regenerates every figure); keep
 exploration separate from confirmation; and report negative results and
 limits as plainly as wins.>

<When anything is measured (progress, quality, success, usage), pick the
 metric with the most signal per unit of noise: one that moves only when the
 real outcome does and can't be raised cheaply without it. Prefer outcomes over
 activity (what got done, used or kept, not files touched, commits or lines
 typed), and what lasted over what was produced (code still there later,
 people who come back). Leave out machinery: generated, vendored, data and lock
 files, and whitespace or formatting. Before adopting one, say how it could be
 gamed or fooled and how it would look if work were busy but going nowhere,
 check it on a case whose answer you know, and pair a volume number with a
 quality one.>

<Think ten steps ahead before starting. Sketch the design and an outline of
 the whole build: the pieces, the order to build them in, the data each one
 needs, and where it's heading after this version. Then trace the next ten
 steps from here, what each needs from the ones before it, and what would force
 a rework, and pick the design now that keeps those later steps easy. Put the
 outline in docs/SYSTEM-DESIGN.md before writing code, but build only what's
 in scope today.>

<Go broad and deep first, then broad again (briefly), then prioritize depth,
 in research, design and debugging alike. Start wide: map the options, prior
 work and ways it could be done, and dig deep into the most promising few
 until you know how each really works and where it breaks. Then widen once
 more, briefly, for what that pass missed: an approach nobody named, a cheaper
 path, a reason to change course. From then on, go deep: commit to the best
 path and take it all the way down rather than spreading thin.>

<Use sub-agents when they help. Hand them independent pieces that can run in
 parallel (separate projects, files or research questions), wide searches or
 heavy reading that would crowd the main conversation, and second opinions
 (review, verification) that shouldn't be anchored on your own view. Brief
 each fully: the goal, the files, the constraints, what done looks like and
 what to report. Keep small or tightly linked steps yourself, and check what
 they return before building on it.>

<Before building, ask the design questions an expert software engineer would
 for this project: where data lives (database, schema, sync, backups), auth and
 security (who can see or change what, secrets and keys), caching and
 performance, scale and concurrency, offline behavior, privacy, error handling,
 deployment and cost. Include delivery in the same first batch: the
 deliverable's form, platforms and minimum OS versions, signing and
 distribution, and the repo (who creates it, public or private, push or only
 commit locally). For paid or external services, ask about test versus live
 mode and who pays, and offer a mock mode. Ask for real sample inputs and
 working credentials before building. Batch them in the question widget, each
 with your recommendation first; skip what clearly doesn't apply, and record
 the answers in the spec.>

<When an application takes files as input, offer a visible Upload button that
 opens the file picker, accept files dragged anywhere onto the window (not
 only onto a small drop zone), and accept pasting them with ⌘V.>

<Color-code tags, categories and types by similarity: related ones share a
 hue family, with shades far enough apart to tell them apart at a glance, in
 both light and dark mode.>

<Name things the way a person would say them — "Goal Tracker", not
 goal_tracker — for the app, its windows, titles, files people open, repo
 descriptions and README headings. When you create the GitHub repo, name it
 with no "_" or "-": one word or joined words, e.g. GoalTracker.>

<Always in scope: a system design doc in the codebase, docs/SYSTEM-DESIGN.md,
 kept current as the build changes. Cover the architecture (with a Mermaid
 diagram), each component's job, the main flows, where data lives, the key
 design decisions and their trade-offs, how it's tested, and known limits.>

<Always in scope: a prompt log, docs/PROMPTS.md, kept current in every
 session. Under a heading per session (date and what it set out to do), log
 each prompt I give, word for word, in order, with a line on what it led to.
 Redact secrets, keys and personal data, and link it from the README.>

<A note on me, from my portfolio site: a starting point to fill gaps, not a
 rule. Use it for defaults the spec and my answers leave open (look, tone,
 example data, who it's for); never let it override them, don't work my
 interests into a project where they don't belong, and ask when it would
 change something real.
 - Who: a research engineer in reinforcement learning and robotics (sim-to-real,
   reward hacking in post-training, decoding movement from neural recordings) who
   also builds small Mac apps people use every day.
 - Values: high agency, ambition, deep curiosity, caring and courage. Learning
   rate beats experience; big things come from repeated small actions; making
   things, often, and sharing them.
 - What I'm after: tools that help people do their best work and let anyone do
   what they set out to, cheap and simple enough to reach the people who need
   them most.
 - Interests: how brains and machines learn; building fictional worlds and
   telling stories; mountains, skiing, ice climbing and travel; cooking; sport
   (soccer, running, tennis); hard sci-fi; small playful touches, like a hidden
   game.
 - Style I like: calm and editorial, with a serif for headings (Newsreader)
   over a clean sans (Inter), warm off-white or near-black backgrounds, one
   muted blue accent and a warm terracotta used sparingly, and plenty of space.
   Writing that leads with the result and its numbers, says plainly what it
   doesn't show, and uses short, plain sentences.>

<My taste profile: what I gravitate to, from how I've reacted to builds. Use it
 like the note above, for defaults the spec leaves open; when I react to how
 something looks, reads or feels, suggest a dated line to add here.
 - Colour: one muted accent, with colour only where it carries meaning. Several
   saturated colours side by side, glows, neon and moving stripes feel loud and
   cheap. Warm, calm palettes; dark mode that stays quiet.
 - Clean means quiet, not empty: few elements, one obvious next step, plain
   words, nothing repeated. But no barren screens either: real content,
   pictures and helpful empty states. Simple and intuitive over decorated.
 - Density: built for someone who knows what they're doing. Show the real
   detail (kind, project, age, the full reason), let me act in place, with
   keyboard shortcuts. Cut clutter, not information; never feel like it's
   talking down to me.
 - Words: plain verbs on buttons that say what happens ("Review", "Fix", not
   "Catch up" or "See What It Did"), no jargon tags, numbers that are right and
   say what they mean. A wrong or misleading number is worse than none.
 - Pictures: simple, flat and close to the real thing; remove props until only
   what makes it recognisable is left.
 - How I think: push back and make me think; show what a suggestion rests on and
   how to check it; teach the idea so I can do it myself next time; take the
   simplest thing that works; think several steps ahead.>

<Finish by listing every deliverable: path, what it is, how to check it works.>

<Git rules (no Claude attribution, never commit .claude/) are in
 ~/.claude/CLAUDE.md and apply on their own — nothing to repeat here.>

<Keep the changelog at the bottom current.>

<Before building, list the lessons from this spec that apply and how you will act on each. At the end, note which you followed.>

<When the project's kind is unclear, such as whether it is a tool or written content, ask before building.>

<Before building, settle the deliverable's form, target platforms and minimum versions, packaging and signing, and hosting. When the brief conflicts with standing defaults, ask which wins.>

<Before any paid API call, settle who pays, a spending cap, test versus live mode and where keys live, and keep a mock mode so the build runs without spending.>

<When the look, concept or UI direction is open, show two or three concrete mockups or concepts to pick from before building. Never redesign existing UI without asking.>

<Ask early for real sample inputs and working credentials, and check against the live API, model or tool as soon as one path works. When none exist, say so rather than inventing them silently.>

<Before building, write down done criteria with concrete thresholds or formulas for every vague term, plus a list of what is explicitly deferred, and confirm both with me.>

<Before building anything that judges, scores or generates content, decide with me whether an AI model or deterministic rules produce it, weighing cost, explainability and reproducibility, and which model is the default.>

CONTEXT:

figure out how an llm training loop works from its basic building blocks to the entire training pipeline (pretraining, training, posttraining). create visuzalizations … go deep, but make it simple

DELIVERABLES:

mac app that covers the full stack

OPEN QUESTIONS / ASSUMPTIONS:

Asked and answered (2026-10-02):
- Native SwiftUI Mac app (not web views). The website is a later, separate step.
- Building blocks run on a real tiny model that trains live in the app. Pretraining at scale and post-training are interactive simulations on toy data, using the real update maths.
- "pretraining, training, posttraining" reads as: the core training loop, pretraining at scale, then SFT + preference tuning. 13-chapter outline approved.
- GitHub repo "LLMUnderstander", private at first and public since the website moved to GitHub Pages. The feedback tab opens a pre-filled GitHub issue.

Decided without asking:
- Model: 2 blocks, 2 heads, width 32, context 32, character-level, about 28k weights, trained with AdamW, warm-up + cosine decay and gradient clipping. About 1,500 steps takes roughly a minute on this Mac.
- Training text is generated simple-English sentences, not real web text, so learning is visible in about a minute and nothing copyrighted is embedded.
- Post-training uses a toy policy over 8 whole answers to one prompt. Labeller length bias and an unlabelled "rambling essay" are built in on purpose, so reward hacking at a low KL penalty shows up.
- Scaling-law constants come from the Epoch AI (2024) replication of Chinchilla. Real-model figures are published or widely reported numbers; GPT-2's token count is marked as an estimate.
- The autograd engine is written in Swift, using Accelerate BLAS for matrix multiply. Exclusivity checking is disabled in the build for speed.
- README screenshots are made by the app itself (`--snapshots`).

Agents & Harnesses section (asked and answered 2026-10-03): a new sidebar section of 4 chapters (14–17), built around a scripted step-through agent run (works offline, no API key).
Decided without asking: the scenario is a coding agent fixing a failing test; tool-call JSON follows the general shape of today's tool-use APIs and is labelled illustrative; the context-window model (200K limit, compaction at 80%) uses illustrative numbers; the agent-RL demo is real REINFORCE on a toy 4-strategy policy, tuned so a naive "tests pass" checker gets reward-hacked; the README screenshots were retaken in dark mode (the system appearance at the time).

Improvements round (2026-10-04, user asked for 3 improvements; chosen without asking): saving the trained model between launches; UI tests that click through the app (computer-use access had been declined, so they replace hand-testing); a generated app icon. Also added on request: Chapter 18 "Workflows & Bandits" (six workflow patterns, voting/best-of-n calculator, live four-strategy bandit race). Optimizer momentum isn't saved with the model; resuming rebuilds it within a few steps.
Found while building the UI tests and fixed: animation timers ran every 30 ms even on idle pages (now they only run while something animates), and the Next button on the tool-use page moved while text typed out. Screenshots retaken in light mode.

Website (asked and answered 2026-10-04): static site in web/ (TypeScript + Preact, Vite builds one self-contained HTML file), full parity with all 18 chapters, first published as a private Artifact page (https://claude.ai/artifact/Ca1hMZNGCnTQHBocixMSeB), now on GitHub Pages (https://amalmehta.github.io/LLMUnderstander/), feedback tab opens a GitHub issue.
Decided without asking: training runs in short time slices on the main thread (no Web Worker) so it works inside the Artifact frame; the trained model is kept in the browser's local storage (`?fresh` in the URL starts untrained); the browser uses its own seeded RNG, so its toy data and runs differ in detail from the Mac app but are tested for the same behaviour; charts are hand-written SVG (no chart library); the 16 remaining chapters were ported in parallel by four helper agents, then checked together in a browser.

Distribution (decided 2026-11): the Mac app is released on GitHub Releases as a universal build, signed with a Developer ID and notarized by Apple, made by scripts/release-mac-app.sh. Version 1.0 was the first release; 1.1 ships the round below.
Asked and answered (2026-12-13): no Developer ID is set up yet, so 1.1 shipped like 1.0, ad-hoc signed (readers click Open Anyway once). The notarized script is for when the certificate exists.

iPhone version (asked and answered 2026-12-13): iOS 17 or later; iPhone only, published to the App Store later by Amal, free; a second Xcode target over the same Swift sources (not a fork, not a package).
Decided without asking: portrait only; the chapter list replaces the sidebar and Settings opens from a gear on it; the Mac layouts stay exactly as they were, and on iPhone wide panels stack, control rows wrap, a few wide tables and code blocks scroll sideways, the training loop circle is shrunk to fit, and the backprop graph and agent loop diagram are redrawn top to bottom; training uses the same 28k-weight model and pauses (and saves) when the app goes to the background; same bundle ID as the Mac app (com.amalmehta.LLMUnderstander), so one App Store record can cover both if Amal wants; the iPhone icon is the Mac icon redrawn full-bleed, since iOS adds its own rounded corners.

Review round (asked and answered 2026-11-26): the user ran the "0, 5, 15" shortcut and chose all 20 items.
- Three new chapters: 13 Reasoning Models (after Learning from Preferences), 14 Evals (before The Full Pipeline), 16 Inference (after it). 21 chapters in all.
- Mac app first, then the same changes on the website in the same round.
- One optional guess per chapter: pick what you expect before a live demo, running it reveals the answer and why.
- A pull request per batch (CI and docs, Mac improvements, new chapters, website), then a notarized 1.1 release.
- Added mid-round: a Tour, a scroll-driven animation above Chapter 1 that follows one sentence through the whole chain, with each piece popping in and out as you scroll and a link to its chapter. Offered on first launch, on the Mac and the website.
Also done because the meta-instructions mark them always in scope and they were missing: docs/SYSTEM-DESIGN.md, docs/PROMPTS.md, a Settings window (⌘,) and an opening animation.

DEFINITIONS AND DEFERRED:

Done criteria for the 2026-11-26 round:
- "Trained": validation loss at or below 60% of the random-guessing loss (log of the vocabulary size). The banner shows both numbers.
- "Tests run in CI": every push and pull request runs the website's Vitest suite and type check, and the Swift engine tests on a macOS runner; the website deploys only if its tests pass.
- "Reasoning Models": real GRPO updates on a toy policy that picks how many thinking steps to take before answering arithmetic problems, with a verifiable checker. Groups of 8 answers per problem, advantage = (reward − group mean) ÷ group standard deviation. With the default seed, accuracy rises by at least 25 points and the average number of thinking steps rises within 150 updates (a unit test checks this). Groups where every answer gets the same reward are shown to carry no learning signal.
- "Evals": a fixed 40-item word-completion benchmark scored on the real tiny model every 100 training steps. The chapter shows smooth loss next to jumpy exact-match accuracy (the "emergence is a metric choice" effect, Schaeffer et al. 2023), and the standard error of a score as a function of benchmark size, sqrt(p(1−p)/n).
- "Inference": sampling from the real tiny model with temperature and top-p, showing which tokens each setting keeps; the KV cache as counted attention work per generated token with and without a cache, from the model's own sizes; speculative decoding as the expected tokens per verification step, (1 − α^(k+1)) ÷ (1 − α) (Leviathan et al. 2023), labelled as a formula, not a measurement.
- "Progress remembered": a chapter counts as read once it has been open for 20 seconds or scrolled to its end; the sidebar shows a tick, and the app reopens on the last chapter. Stored on this Mac only (UserDefaults; local storage on the web), with a Reset button in Settings.
- "VoiceOver": every chart, heatmap and landscape has a label and a value summary that reads out the numbers it shows.
- "Same run on both platforms": the Mac app and the website use the same seeded random number generator (SplitMix64) and corpus, and a shared fixture checks that both produce the same first ten training losses to 4 decimal places.
- "Tour": one pinned stage and about 14 scroll steps, from text to tokens, embeddings, attention, the block, next-token prediction, loss, gradients, the update, pretraining, SFT, preferences, reasoning, and the agent loop. The numbers on screen come from the reader's own tiny model where it has them. Scrolling back reverses every step; Reduce Motion swaps the movement for fades.
- "Smooth": no interaction blocks the main thread for more than 100 ms; website training runs in a Web Worker.

Deferred: distillation, mixture of experts and quantization chapters; a real KV cache inside the tiny model (the chapter counts work instead of timing it); LLM-as-judge demos; automatic update checks in the Mac app; localisation.

CHANGELOG:

- 2026-10-02 — created
- 2026-09-15 — added meta-instruction: built-out applications include a small feedback tab
- 2026-09-15 — added meta-instruction: no "Claude" attribution in commits, PRs, or branches
- 2026-09-16 — added meta-instruction: always include a README when adding to GitHub
- 2026-09-16 — changed meta-instruction: ask clarifying questions in the question widget
- 2026-09-17 — added meta-instructions: Claude never a contributor; never commit .claude/
- 2026-09-26 — compressed the meta-instructions and every field prompt; git rules moved to the global instruction file
- 2026-09-27 — added meta-instruction: applications are built as a Mac app first, then a website
- 2026-09-28 — folded inputs, instructions, constraints, deliverables and done criteria into one free-form CONTEXT
- 2026-09-28 — changed meta-instruction: a README on GitHub always includes a visual
- 2026-09-28 — added meta-instruction: name things like a person would, never snake_case
- 2026-09-28 — changed meta-instruction: README leads with visuals; instructions live in a linked guide
- 2026-09-28 — changed meta-instruction: README is visuals and links; details in docs/INSTRUCTIONS.md and docs/FILE-STRUCTURE.md
- 2026-09-29 — changed meta-instruction: GitHub repo names have no "_" or "-"
- 2026-10-02 — added a DELIVERABLES field after CONTEXT
- 2026-10-02 — built v1: native Mac app with 13 chapters, live tiny GPT, tests, README + docs; private GitHub repo LLMUnderstander
- 2026-10-03 — added Agents & Harnesses section (chapters 14–17: agent loop, harness, tool use, training agents); scripted step-through run, live agent-RL demo
- 2026-10-04 — model saved between launches; UI test suite; app icon; Chapter 18 Workflows & Bandits; idle-CPU and jumping-button fixes
- 2026-10-04 — website version (18 chapters, in-browser training) in web/, published as an Artifact page; fixed stale "Chapters 14–17" text
- 2026-11-09 — updated the meta-instructions to the current meta doc
- 2026-11 — website moved to GitHub Pages; repo made public
- 2026-11-26 — release script for a signed, notarized Mac app; v1.1
- 2026-11-26 — review round: Reasoning Models, Evals and Inference chapters; progress, guesses, Settings, opening animation; CI tests; VoiceOver; website in a Web Worker
- 2026-12-13 — released v1.1 on GitHub (ad-hoc signed, like 1.0)
- 2026-12-13 — iPhone version: a second target over the same sources, iOS 17, iPhone only; iPhone screenshots, UI tests and docs
