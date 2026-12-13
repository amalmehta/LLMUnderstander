# Prompt Log

Each session's prompts, word for word and in order, with a line on what each led to. Sessions before 2026-11-26 weren't logged here; their decisions are in the [project brief](../llm%20understander.md).

## 2026-11-26 — Release script, then a review round of 20 changes

1. "Review the uncommitted changes, commit them in sensible commits with clear messages, and push. Don't commit secrets or build output."
   Committed the release script and docs, then the version bump to 1.1, on a branch and pushed it.
2. (Create PR)
   Opened pull request #1.
3. "merge it"
   Rebase-merged pull request #1 into main.
4. `git restore project.yml docs/INSTRUCTIONS.md "LLM Understander.xcodeproj/project.pbxproj" && rm scripts/release-mac-app.sh && git pull` (run as a shell command)
   It ran in the worktree instead of the main checkout; the deleted script was restored and the main checkout was cleaned and pulled.
5. "0, 5, 15"
   The N,N,N shortcut: listed 5 things to add and 15 to improve, ranked by impact.
6. "Just improvements 1–5", then "do all"
   Building all 20. Answers to the follow-up questions: three new chapters (Reasoning Models, Evals, Inference), Mac first then the website, one guess per chapter, a pull request per batch then release 1.1.
7. "there should be an interactive mode where theres a scrollable animation in which things pop in and out and make it easy to visualize how everything in the chain works"
   Showed three concepts; chosen: a Tour above Chapter 1 that follows one sentence through the whole chain, on the Mac and the website.

## 2026-12-13 — Release 1.1, then an iPhone version

This session was started by another session, which passed on Amal's two choices for the repo.

1. The task (written by the starting session; background trimmed): "Two tasks in this repo, in this order. … **Ship the v1.1 Mac release.** Amal approved it ("Yes, release 1.1"). Build and package the Mac app the same way v1.0 was … so `LLM-Understander.zip` is the asset name and `https://github.com/amalmehta/LLMUnderstander/releases/latest/download/LLM-Understander.zip` serves 1.1. Run the tests first. Release notes: a few plain lines on what changed since v1.0, from the git log. Done = a public v1.1 release whose zip downloads, unzips and launches. **Build an iPhone version that matches the Mac app.** Same chapters, content and look as the Mac app, adapted to iPhone (navigation, layout, touch), sharing code with the Mac target wherever it can rather than forking it. The live tiny-transformer training must work on device, sized for an iPhone. Before building, ask Amal the design questions the spec asks for (minimum iOS version, iPad or iPhone only, shared vs. separate target, distribution plan: App Store later, free) as multiple-choice questions with a recommendation first. Verify in the iOS Simulator with screenshots of each chapter. Don't submit to App Store Connect or TestFlight; that's Amal's. Done = the iOS target builds and runs in the simulator, tests pass, README and docs updated (an iPhone section with screenshots), committed on this branch, and a PR to main opened (ask Amal before merging)."
2. Answers to the four questions: "Like v1.0, now" (1.1 ad-hoc signed, as no Developer ID is set up on this Mac), "iOS 17", "iPhone only, App Store later", "New iOS target, same sources".
   Released v1.1 on GitHub. Built the iPhone app as a second target over the same Swift files, checked every chapter in the simulator, and opened a pull request.
