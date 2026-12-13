import XCTest

/// Taps through the iPhone app the way a reader would: the chapter list, every chapter,
/// the Tour, the Next button, a guess, and Settings.
final class PhoneUITests: XCTestCase {
    var app: XCUIApplication!

    static let titles = [
        "The Big Picture", "Text into Tokens", "Embeddings", "Attention", "The Transformer Block",
        "Predicting the Next Token", "Backpropagation", "The Optimizer", "The Training Loop",
        "Pretraining at Scale", "Supervised Fine-Tuning", "Learning from Preferences", "Reasoning Models",
        "Evals", "The Full Pipeline", "Inference",
        "From Model to Agent", "The Harness", "Tool Use, Step by Step", "Training Models to Be Agents", "Workflows & Bandits",
    ]

    override func setUp() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchArguments = ["--ui-testing"]
        app.launch()
    }

    override func tearDown() {
        app.terminate()
    }

    /// A fresh install opens on the Tour; Back leads to the chapter list.
    private func backToList() {
        // Launch can take a while on a busy machine: wait for the first screen.
        XCTAssertTrue(app.navigationBars.firstMatch.waitForExistence(timeout: 60), "the app didn't finish launching")
        let list = app.navigationBars["LLM Understander"]
        if list.exists { return }
        app.navigationBars.buttons.element(boundBy: 0).tap()
        XCTAssertTrue(list.waitForExistence(timeout: 5), "the chapter list didn't come back")
    }

    private func open(_ number: Int, _ title: String) {
        backToList()
        // The row, whatever element type the list exposes it as; tapping it selects the row.
        let row = app.descendants(matching: .any)
            .matching(NSPredicate(format: "label CONTAINS %@", "\(number). \(title)")).firstMatch
        // Keep the row clear of the Feedback tab pinned at the bottom of the list.
        let bottom = app.buttons["Feedback"].firstMatch.frame.minY
        for _ in 0..<8 where !row.isHittable || row.frame.maxY > bottom - 8 { app.swipeUp(velocity: .slow) }
        row.tap()
        XCTAssertTrue(app.navigationBars[title].waitForExistence(timeout: 20), "chapter \(number) didn't open")
    }

    func testEveryChapterOpensFromTheList() {
        for (i, t) in Self.titles.enumerated() { open(i + 1, t) }
    }

    func testOpensOnTheTourAndScrolls() {
        let stage = app.otherElements.matching(NSPredicate(format: "label BEGINSWITH %@", "Tour stage:")).firstMatch
        XCTAssertTrue(stage.waitForExistence(timeout: 60))
        XCTAssertTrue(stage.label.contains("It starts as text"))
        for _ in 0..<4 { app.swipeUp() }
        sleep(1)
        XCTAssertFalse(stage.label.contains("It starts as text"), "scrolling should move the stage on (now: \(stage.label))")
    }

    func testNextButtonMovesOn() {
        open(4, "Attention")
        let next = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Next: The Transformer Block")).firstMatch
        for _ in 0..<30 where !next.isHittable { app.swipeUp() }
        next.tap()
        XCTAssertTrue(app.navigationBars["The Transformer Block"].waitForExistence(timeout: 5))
    }

    func testGuessRevealsTheAnswer() {
        open(4, "Attention")
        app.buttons["No"].firstMatch.tap()
        XCTAssertTrue(app.buttons["Guess again"].firstMatch.waitForExistence(timeout: 5))
    }

    func testSettingsOpensAndCloses() {
        backToList()
        app.navigationBars["LLM Understander"].buttons["Settings"].tap()
        XCTAssertTrue(app.staticTexts["Chapters read"].waitForExistence(timeout: 5))
        app.buttons["Done"].tap()
        XCTAssertTrue(app.navigationBars["LLM Understander"].waitForExistence(timeout: 5))
    }
}
