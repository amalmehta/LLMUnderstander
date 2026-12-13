import SwiftUI
#if os(macOS)
import AppKit

/// Developer tool: `LLM Understander --snapshots <folder>` trains the tiny model,
/// visits every chapter and saves a PNG of the window (used for the README).
enum Snapshotter {
    @MainActor
    static func runIfRequested(_ app: AppState) async {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--snapshots"), i + 1 < args.count else { return }
        let dir = URL(fileURLWithPath: args[i + 1])
        // README screenshots are light mode whatever the Mac is set to; `--dark` for dark ones.
        NSApp.appearance = NSAppearance(named: args.contains("--dark") ? .darkAqua : .aqua)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? await Task.sleep(for: .seconds(1))
        // `--tall` makes the window taller than the screen so whole chapters fit (for reviewing).
        let height = args.contains("--tall") ? 3200.0 : 880.0
        if let w = NSApp.windows.first {
            w.setContentSize(NSSize(width: 1320, height: height))
            w.setFrameTopLeftPoint(NSPoint(x: 40, y: (NSScreen.main?.frame.maxY ?? 900) - 30))
        }
        NSApp.activate(ignoringOtherApps: true)
        // Exercise the real background training path first, then finish synchronously.
        app.trainer.start()
        try? await Task.sleep(for: .seconds(4))
        app.trainer.pause()
        try? await Task.sleep(for: .seconds(0.5))
        app.trainer.trainNow(steps: 1200 - app.trainer.step)
        for c in Chapter.allCases {
            app.selected = c
            try? await Task.sleep(for: .seconds(2.5))
            save(to: dir.appendingPathComponent(c.isTour ? "00 Tour.png" : String(format: "%02d %@.png", c.number, c.title)))
        }
        NSApp.terminate(nil)
    }

    /// Ask the system screenshot tool for just this app's window (works even if other windows overlap it).
    @MainActor
    private static func save(to url: URL) {
        guard let window = NSApp.windows.first(where: { $0.isVisible && $0.contentView != nil && $0.frame.width > 600 }) else { return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        p.arguments = ["-x", "-o", "-l", "\(window.windowNumber)", url.path]
        try? p.run()
        p.waitUntilExit()
    }
}
#else
import UIKit

/// Developer tool for the iPhone app, driven by scripts/take-ios-screenshots.sh:
/// launched with `--snapshots <folder>` (a folder on the Mac; the Simulator can write there),
/// it trains the tiny model, then opens each page in turn and writes `ready.txt` naming it.
/// The script screenshots the Simulator and deletes the file, and the app moves on.
/// With `--long` it also renders each whole page, top to bottom, for reviewing layouts.
enum Snapshotter {
    @MainActor
    static func runIfRequested(_ app: AppState) async {
        let args = CommandLine.arguments
        // `--open <chapter key>` jumps straight to a page, for checking one layout by hand.
        if let o = args.firstIndex(of: "--open"), o + 1 < args.count,
           let c = Chapter.allCases.first(where: { $0.key == args[o + 1] }) {
            app.selected = c
        }
        guard let i = args.firstIndex(of: "--snapshots"), i + 1 < args.count else { return }
        let dir = URL(fileURLWithPath: args[i + 1])
        let long = args.contains("--long")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? await Task.sleep(for: .seconds(1))
        // Exercise the real background training path first, then finish synchronously.
        app.trainer.start()
        try? await Task.sleep(for: .seconds(4))
        app.trainer.pause()
        try? await Task.sleep(for: .seconds(0.5))
        app.trainer.trainNow(steps: 1200 - app.trainer.step)
        let marker = dir.appendingPathComponent("ready.txt")
        for c in Chapter.allCases {
            app.selected = c
            try? await Task.sleep(for: .seconds(2.5))
            let name = c.isTour ? "00 Tour" : String(format: "%02d %@", c.number, c.title)
            if long { renderWholePage(c, app: app, to: dir.appendingPathComponent("long/\(name).png")) }
            try? name.write(to: marker, atomically: true, encoding: .utf8)
            for _ in 0..<150 where FileManager.default.fileExists(atPath: marker.path) {
                try? await Task.sleep(for: .seconds(0.1))
            }
        }
        try? "done".write(to: dir.appendingPathComponent("done.txt"), atomically: true, encoding: .utf8)
    }

    /// The whole page at iPhone width, for checking that nothing runs off the side.
    /// (Controls backed by UIKit, like sliders and text fields, render as placeholders.)
    @MainActor
    private static func renderWholePage(_ c: Chapter, app: AppState, to url: URL) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let page = ChapterView(chapter: c)
            .environment(app)
            .environment(\.chapterPageScrolls, false)
            .frame(width: 393)
            .background(Color.pageBackground)
        let r = ImageRenderer(content: page)
        r.scale = 2
        r.proposedSize = ProposedViewSize(width: 393, height: nil)
        if let data = r.uiImage?.pngData() { try? data.write(to: url) }
    }
}
#endif
