import AppKit
import Darwin
import QuartzCore
import WebKit

private enum DesktopHelper {
    static func run(resources: URL, check: Bool, deadline: DispatchTime) -> (url: URL?, reason: String) {
        let process = Process()
        process.executableURL = resources.appendingPathComponent("runtime/bin/python3.12")
        process.arguments = ["-I", "-B", "-m", "privacy_gateway.desktop", "--resources", resources.path]
            + (check ? ["--check"] : [])
        var environment = ProcessInfo.processInfo.environment
        for key in ["PYTHONHOME", "PYTHONPATH", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"] {
            environment.removeValue(forKey: key)
        }
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        process.environment = environment
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        let exited = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in exited.signal() }
        guard DispatchTime.now() < deadline else { return (nil, "service_start_timeout") }
        do {
            try process.run()
        } catch {
            return (nil, "runtime_unavailable")
        }
        guard exited.wait(timeout: deadline) == .success else {
            if process.isRunning, process.processIdentifier > 0 { kill(process.processIdentifier, SIGKILL) }
            return (nil, "service_start_timeout")
        }
        let reader = output.fileHandleForReading
        defer { try? reader.close() }
        let fd = reader.fileDescriptor
        guard fcntl(fd, F_SETFL, O_NONBLOCK) == 0 else { return (nil, "service_start_failed") }
        let limit = 4096
        var bytes = [UInt8](repeating: 0, count: limit)
        let count = read(fd, &bytes, limit)
        guard count > 0, count < limit,
              let reply = try? JSONDecoder().decode([String: String].self, from: Data(bytes.prefix(count)))
        else { return (nil, "service_start_failed") }
        guard process.terminationStatus == 0, let address = reply["url"] else {
            return (nil, reply["error"] ?? "service_start_failed")
        }
        guard let url = URL(string: address), url.scheme == "http",
              url.host == "127.0.0.1" || url.host == "[::1]" || url.host == "::1",
              let port = url.port, (1...65535).contains(port),
              url.user == nil, url.password == nil, url.path == "/", url.query == nil,
              let fragment = url.fragment, fragment.hasPrefix("token="), fragment.count > 6
        else { return (nil, "gateway_identity_unverified") }
        return (url, "")
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var statusItem: NSStatusItem!
    let statusLine = NSMenuItem(title: "Запускаем шлюз…", action: nil, keyEquivalent: "")
    var loading: NSTextField!
    var detail: NSTextField!
    var progress: NSProgressIndicator!
    var surface: NSView!
    var overlay: NSView!
    var retryButton: NSButton!
    var panelURL: URL?
    var requestID: UUID?
    var reconnectAfterCheck = false
    var watchdog: DispatchWorkItem?
    var recoveryAttempts = 0
    var selectionService: SelectionService?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
        let mainMenu = NSMenu()
        let applicationItem = NSMenuItem()
        let applicationMenu = NSMenu()
        applicationMenu.addItem(withTitle: "Открыть панель", action: #selector(showWindow), keyEquivalent: "0")
        applicationMenu.addItem(withTitle: "Подключиться заново", action: #selector(reloadPanel), keyEquivalent: "r")
        applicationMenu.addItem(.separator())
        applicationMenu.addItem(withTitle: "Закрыть окно", action: #selector(closeWindow), keyEquivalent: "w")
        applicationMenu.addItem(withTitle: "Выйти из панели", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        applicationItem.submenu = applicationMenu
        mainMenu.addItem(applicationItem)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Правка")
        editMenu.addItem(withTitle: "Отменить", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Вырезать", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Копировать", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Вставить", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Выделить всё", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)
        NSApp.mainMenu = mainMenu

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1200, height: 850), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "Local Privacy"
        window.minSize = NSSize(width: 760, height: 580)
        window.isReleasedWhenClosed = false
        window.center()
        surface = NSView(frame: NSRect(x: 0, y: 0, width: 1200, height: 850))
        surface.wantsLayer = true
        window.contentView = surface
        overlay = NSView(frame: surface.bounds)
        overlay.autoresizingMask = [.width, .height]
        overlay.wantsLayer = true
        let backdrop = CAGradientLayer()
        backdrop.frame = overlay.bounds
        backdrop.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
        backdrop.startPoint = CGPoint(x: 0, y: 1)
        backdrop.endPoint = CGPoint(x: 1, y: 0)
        backdrop.colors = [
            NSColor(srgbRed: 0.13, green: 0.10, blue: 0.28, alpha: 1).cgColor,
            NSColor(srgbRed: 0.04, green: 0.05, blue: 0.10, alpha: 1).cgColor,
            NSColor(srgbRed: 0.04, green: 0.17, blue: 0.20, alpha: 1).cgColor
        ]
        overlay.layer?.addSublayer(backdrop)
        surface.addSubview(overlay)
        loading = NSTextField(labelWithString: "")
        loading.font = .systemFont(ofSize: 22, weight: .semibold)
        loading.alignment = .center
        loading.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(loading)
        detail = NSTextField(wrappingLabelWithString: "")
        detail.font = .systemFont(ofSize: 15)
        detail.textColor = .secondaryLabelColor
        detail.alignment = .center
        detail.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(detail)
        progress = NSProgressIndicator()
        progress.style = .spinning
        progress.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(progress)
        retryButton = NSButton(title: "Повторить", target: self, action: #selector(reloadPanel))
        retryButton.bezelStyle = .rounded
        retryButton.keyEquivalent = "\r"
        retryButton.translatesAutoresizingMaskIntoConstraints = false
        retryButton.isHidden = true
        overlay.addSubview(retryButton)
        NSLayoutConstraint.activate([
            loading.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            loading.centerYAnchor.constraint(equalTo: overlay.centerYAnchor, constant: -20),
            loading.widthAnchor.constraint(lessThanOrEqualTo: overlay.widthAnchor, constant: -48),
            detail.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            detail.topAnchor.constraint(equalTo: loading.bottomAnchor, constant: 10),
            detail.widthAnchor.constraint(equalToConstant: 440),
            progress.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            progress.bottomAnchor.constraint(equalTo: loading.topAnchor, constant: -24),
            retryButton.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            retryButton.topAnchor.constraint(equalTo: detail.bottomAnchor, constant: 24)
        ])
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.title = "LP"
        statusItem.button?.image = NSImage(systemSymbolName: "shield", accessibilityDescription: "Local Privacy")
        statusItem.button?.imagePosition = .imageLeading
        let statusMenu = applicationMenu.copy() as! NSMenu
        statusLine.isEnabled = false
        statusMenu.insertItem(statusLine, at: 0)
        statusMenu.insertItem(.separator(), at: 1)
        statusMenu.delegate = self
        statusItem.menu = statusMenu
        if let resources = Bundle.main.resourceURL {
            selectionService = SelectionService(python: resources.appendingPathComponent("runtime/bin/python3.12"))
            NSApp.servicesProvider = selectionService
        }
        showWindow()
        startService()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func setStatus(_ message: String) {
        statusLine.title = message
        statusItem.button?.toolTip = "Local Privacy · " + message
    }

    func menuWillOpen(_ menu: NSMenu) {
        checkService()
    }

    func checkService(reconnect: Bool = false) {
        guard let previous = panelURL, overlay.isHidden else { return }
        reconnectAfterCheck = reconnectAfterCheck || reconnect
        guard requestID == nil else { return }
        setStatus("Проверяем шлюз…")
        runDesktop(check: true) { url, _ in
            let reopen = self.reconnectAfterCheck
            self.reconnectAfterCheck = false
            if let url {
                self.setStatus("Шлюз работает в фоне")
                if reopen && url != previous { self.openPanel(url) }
            } else if reopen {
                self.startService()
            } else {
                self.setStatus("Шлюз не отвечает")
            }
        }
    }

    @objc func showWindow() {
        let reopening = !window.isVisible || window.isMiniaturized
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        if reopening { checkService(reconnect: true) }
    }

    @objc func closeWindow() {
        window.close()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func runDesktop(check: Bool = false, completion: @escaping @MainActor @Sendable (URL?, String) -> Void) {
        guard let resources = Bundle.main.resourceURL else {
            completion(nil, "runtime_unavailable")
            return
        }
        let id = UUID()
        requestID = id
        let deadline = DispatchTime.now() + .seconds(check ? 5 : 25)
        let finish: @MainActor @Sendable (URL?, String) -> Void = { [weak self] url, reason in
            guard let self, self.requestID == id else { return }
            self.requestID = nil
            completion(url, reason)
        }
        DispatchQueue.main.asyncAfter(deadline: deadline) { finish(nil, "service_start_timeout") }
        if !check {
            DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self] in
                guard let self, self.requestID == id else { return }
                self.detail.stringValue = "Запуск занимает больше времени. Проверьте, не запрашивает ли macOS доступ к связке ключей."
                self.announce(self.detail.stringValue)
            }
        }
        DispatchQueue.global(qos: .userInitiated).async {
            let result = DesktopHelper.run(resources: resources, check: check, deadline: deadline)
            DispatchQueue.main.async { finish(result.url, result.reason) }
        }
    }

    func resetPanel() {
        requestID = nil
        reconnectAfterCheck = false
        watchdog?.cancel()
        watchdog = nil
        web?.navigationDelegate = nil
        web?.stopLoading()
        web?.removeFromSuperview()
        web = nil
        panelURL = nil
    }

    func showProgress(_ title: String, _ description: String) {
        resetPanel()
        setStatus(title)
        loading.stringValue = title
        detail.stringValue = description
        retryButton.isHidden = true
        progress.setAccessibilityLabel(title)
        progress.isHidden = false
        progress.startAnimation(nil)
        overlay.isHidden = false
    }

    func startService() {
        guard requestID == nil || panelURL != nil else { return }
        showProgress("Запускаем Local Privacy…", "Подключаемся к шлюзу на этом Mac.")
        runDesktop { url, reason in
            if let url {
                self.openPanel(url)
            } else {
                self.startFailed(reason)
            }
        }
    }

    func showFailure(_ title: String, _ description: String) {
        resetPanel()
        setStatus(title)
        progress.stopAnimation(nil)
        progress.isHidden = true
        loading.stringValue = title
        detail.stringValue = description
        retryButton.isHidden = false
        overlay.isHidden = false
        window.makeFirstResponder(retryButton)
        announce(title + ". " + description)
    }

    func announce(_ message: String) {
        guard let window, window.isKeyWindow else { return }
        NSAccessibility.post(element: window, notification: .announcementRequested, userInfo: [
            .announcement: message,
            .priority: NSAccessibilityPriorityLevel.high.rawValue
        ])
    }

    func startFailed(_ reason: String) {
        switch reason {
        case "model_install_required", "model_integrity_failed":
            let title = reason == "model_install_required" ? "Встроенная модель не найдена" : "Файлы встроенной модели повреждены"
            showFailure(title, "Переустановите Local Privacy из полного архива приложения. Модель GLiNER входит в комплект.")
        case "runtime_unavailable":
            showFailure("Не удалось запустить Local Privacy", "Переустановите приложение из полного архива и откройте его снова.")
        case "service_install_failed":
            showFailure("Не удалось запустить фоновую службу", "Разрешите фоновую работу Local Privacy в системных настройках macOS и повторите попытку.")
        case "gateway_identity_unverified":
            showFailure("Не удалось подтвердить подлинность шлюза", "Проверьте, не запущена ли другая копия шлюза на этом Mac. Закройте её и повторите попытку.")
        case "service_start_timeout":
            showFailure("Шлюз не ответил вовремя", "Если macOS запрашивает доступ к связке ключей, ответьте в системном окне. Затем повторите попытку.")
        case "keychain_unavailable":
            showFailure("Связка ключей недоступна", "Разблокируйте связку ключей macOS и повторите попытку.")
        default:
            showFailure("Не удалось запустить шлюз", "Проверьте, что порт шлюза свободен и связка ключей macOS доступна. Затем повторите попытку.")
        }
    }

    func openPanel(_ url: URL) {
        showProgress("Открываем панель…", "Локальный шлюз отвечает.")
        panelURL = url
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        web = WKWebView(frame: surface.bounds, configuration: configuration)
        web.autoresizingMask = [.width, .height]
        web.navigationDelegate = self
        surface.addSubview(web, positioned: .below, relativeTo: overlay)
        var address = URLComponents(url: url, resolvingAgainstBaseURL: false)
        address?.queryItems = [URLQueryItem(name: "panel", value: UUID().uuidString)]
        let timeout: TimeInterval = 12
        guard let target = address?.url,
              web.load(URLRequest(url: target, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)) != nil
        else {
            panelFailed()
            return
        }
        let pending = DispatchWorkItem { [weak self, weak web] in
            guard let self, let web, self.web === web, !self.overlay.isHidden else { return }
            self.showFailure("Панель не ответила вовремя", "Не удалось загрузить окно управления. Повторите подключение к шлюзу.")
        }
        watchdog = pending
        DispatchQueue.main.asyncAfter(deadline: .now() + timeout, execute: pending)
    }

    @objc func reloadPanel() {
        recoveryAttempts = 0
        startService()
        showWindow()
    }

    func panelFailed() {
        showFailure("Не удалось открыть панель", "Повторите подключение к шлюзу. Если ошибка повторится, перезапустите Local Privacy.")
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView === web else { return }
        let pending = watchdog
        let check = "document.documentElement.dataset.panel === 'ready'"
        webView.evaluateJavaScript(check) { [weak self, weak webView] ready, error in
            guard let self, let webView, self.web === webView, self.watchdog === pending else { return }
            guard error == nil, ready as? Bool == true else {
                self.panelFailed()
                return
            }
            pending?.cancel()
            self.watchdog = nil
            self.progress.stopAnimation(nil)
            self.overlay.isHidden = true
            self.setStatus("Шлюз работает в фоне")
            self.window.makeFirstResponder(webView)
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        guard webView === web else { return }
        if overlay.isHidden, (error as? URLError)?.code == .cancelled { return }
        panelFailed()
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        self.webView(webView, didFailProvisionalNavigation: navigation, withError: error)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        guard webView === web else { return }
        if recoveryAttempts == 0 {
            recoveryAttempts += 1
            startService()
        } else {
            showFailure("Панель была остановлена системой", "Повторите подключение к шлюзу.")
        }
    }

    func isPanelOrigin(_ url: URL?) -> Bool {
        guard let url, let origin = panelURL else { return false }
        return url.scheme == origin.scheme && url.host == origin.host && url.port == origin.port
            && url.user == nil && url.password == nil
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
        guard webView === web, let url = action.request.url else {
            decisionHandler(.cancel)
            return
        }
        if isPanelOrigin(url) {
            decisionHandler(.allow)
        } else {
            if action.navigationType == .linkActivated && url.scheme == "https" { NSWorkspace.shared.open(url) }
            decisionHandler(.cancel)
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping @MainActor (WKNavigationResponsePolicy) -> Void) {
        guard webView === web else {
            decisionHandler(.cancel)
            return
        }
        if response.isForMainFrame,
           !isPanelOrigin(response.response.url) || (response.response as? HTTPURLResponse)?.statusCode != 200
            || response.response.mimeType != "text/html" {
            decisionHandler(.cancel)
            panelFailed()
            return
        }
        decisionHandler(.allow)
    }
}

@main
struct LocalPrivacyApplication {
    static func main() {
        let application = NSApplication.shared
        let delegate = AppDelegate()
        application.delegate = delegate
        application.setActivationPolicy(.regular)
        withExtendedLifetime(delegate) { application.run() }
    }
}
