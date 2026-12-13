import SwiftUI
#if os(macOS)
import AppKit
#else
import UIKit
#endif

/// The few places the Mac and iPhone apps differ, kept in one file so the chapters
/// stay shared. Everything else compiles unchanged on both.
enum Platform {
    /// True on iPhone: one narrow column, so side-by-side layouts stack instead.
    #if os(iOS)
    static let compact = true
    #else
    static let compact = false
    #endif

    /// Where the trained model and progress live, as the reader would say it.
    #if os(iOS)
    static let deviceName = "iPhone"
    #else
    static let deviceName = "Mac"
    #endif

    /// "Click" on the Mac, "Tap" on iPhone, for instructions in the chapters.
    static let click = compact ? "Tap" : "Click"

    /// The app's own icon, for the opening animation.
    static var appIcon: Image {
        #if os(macOS)
        Image(nsImage: NSApp.applicationIconImage)
        #else
        if let ui = UIImage(named: "AppIcon") ?? bundleIcon { return Image(uiImage: ui) }
        return Image(systemName: "square.grid.3x3.fill")
        #endif
    }

    #if os(iOS)
    private static var bundleIcon: UIImage? {
        guard let icons = Bundle.main.object(forInfoDictionaryKey: "CFBundleIcons") as? [String: Any],
              let primary = icons["CFBundlePrimaryIcon"] as? [String: Any],
              let files = primary["CFBundleIconFiles"] as? [String], let name = files.last else { return nil }
        return UIImage(named: name)
    }
    #endif
}

extension Color {
    /// Behind cards: the window on the Mac, the grouped background on iPhone.
    static var pageBackground: Color {
        #if os(macOS)
        Color(nsColor: .windowBackgroundColor)
        #else
        Color(uiColor: .systemGroupedBackground)
        #endif
    }

    /// A card or control surface that sits on the page background.
    static var cardBackground: Color {
        #if os(macOS)
        Color(nsColor: .controlBackgroundColor)
        #else
        Color(uiColor: .secondarySystemGroupedBackground)
        #endif
    }
}

extension View {
    /// A text-like button: a link on the Mac, a borderless tinted button on iPhone.
    @ViewBuilder func linkButtonStyle() -> some View {
        #if os(macOS)
        buttonStyle(.link)
        #else
        buttonStyle(.borderless)
        #endif
    }

    /// A checkbox on the Mac; on iPhone, a button that stays highlighted while on.
    @ViewBuilder func checkboxToggleStyle() -> some View {
        #if os(macOS)
        toggleStyle(.checkbox)
        #else
        toggleStyle(.button)
        #endif
    }

    /// Segments on the Mac. On iPhone, a picker with many or long choices doesn't fit
    /// in one segmented row, so it becomes a menu there.
    @ViewBuilder func segmentedOrMenu() -> some View {
        if Platform.compact {
            pickerStyle(.menu)
        } else {
            pickerStyle(.segmented)
        }
    }

    /// Wide tables and strips scroll sideways on iPhone instead of squeezing.
    @ViewBuilder func scrollsSidewaysOnPhone() -> some View {
        if Platform.compact {
            ScrollView(.horizontal, showsIndicators: false) { self.padding(.bottom, 2) }
        } else {
            self
        }
    }

    /// iPhone pickers show only their value, so put the name in front of them there.
    @ViewBuilder func pickerName(_ name: String) -> some View {
        if Platform.compact {
            HStack(spacing: 4) {
                Text(name).foregroundStyle(.secondary)
                self
            }
            // A menu picker squeezed by a wrapping row wraps its value and misreports its height.
            .fixedSize()
        } else {
            self
        }
    }

    /// A fixed width on the Mac; on iPhone it fills the column instead, so nothing runs off screen.
    @ViewBuilder func wideFrame(width: CGFloat, alignment: Alignment = .center) -> some View {
        if Platform.compact {
            frame(maxWidth: .infinity, alignment: alignment)
        } else {
            frame(width: width, alignment: alignment)
        }
    }
}

/// Side by side on the Mac, one above the other on iPhone.
struct AdaptiveStack<Content: View>: View {
    var horizontalAlignment: HorizontalAlignment = .leading
    var verticalAlignment: VerticalAlignment = .center
    var spacing: CGFloat? = nil
    @ViewBuilder var content: Content

    var body: some View {
        let layout = Platform.compact
            ? AnyLayout(VStackLayout(alignment: horizontalAlignment, spacing: spacing))
            : AnyLayout(HStackLayout(alignment: verticalAlignment, spacing: spacing))
        layout { content }
    }
}

/// A row of controls or tiles: one line on the Mac, wrapping onto more lines on iPhone.
struct WrappingRow<Content: View>: View {
    var spacing: CGFloat = 10
    @ViewBuilder var content: Content

    var body: some View {
        if Platform.compact {
            FlowLayout(spacing: spacing) { content }
        } else {
            HStack(spacing: spacing) { content }
        }
    }
}

/// A picture drawn for the Mac's wide window, shrunk as a whole to fit a narrower column
/// (on iPhone), so its parts keep their places instead of piling up. Taps still land where drawn.
struct ScaledToFit<Content: View>: View {
    let width: CGFloat
    let height: CGFloat
    @ViewBuilder var content: Content

    var body: some View {
        if Platform.compact {
            Color.clear
                .aspectRatio(width / height, contentMode: .fit)
                .frame(maxWidth: width)
                .frame(maxWidth: .infinity)
                .overlay {
                    GeometryReader { g in
                        content
                            .frame(width: width, height: height)
                            .scaleEffect(g.size.width / width, anchor: .topLeading)
                    }
                }
        } else {
            content
        }
    }
}
