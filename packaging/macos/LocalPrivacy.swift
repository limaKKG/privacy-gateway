import AppKit
import WebKit

final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var statusItem: NSStatusItem!
    var loading: NSTextField!
    var progress: NSProgressIndicator!
    var surface: NSView!
    var overlay: NSView!
    var retryButton: NSButton!
    var panelURL: URL?
    var watchdog: DispatchWorkItem?
    var starting = false
    var recoveryAttempts = 0
    var selectionService: SelectionService?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let mainMenu = NSMenu()
        let applicationItem = NSMenuItem()
        let applicationMenu = NSMenu()
        applicationMenu.addItem(withTitle: "Открыть Local Privacy", action: #selector(showWindow), keyEquivalent: "0")
        applicationMenu.addItem(withTitle: "Перезагрузить панель", action: #selector(reloadPanel), keyEquivalent: "r")
        applicationMenu.addItem(.separator())
        applicationMenu.addItem(withTitle: "Закрыть окно", action: #selector(closeWindow), keyEquivalent: "w")
        applicationMenu.addItem(withTitle: "Завершить Local Privacy", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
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
        overlay.layer?.backgroundColor = NSColor.windowBackgroundColor.cgColor
        surface.addSubview(overlay)
        loading = NSTextField(labelWithString: "Запускаем локальную защиту…")
        loading.font = .systemFont(ofSize: 20, weight: .medium)
        loading.alignment = .center
        loading.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(loading)
        progress = NSProgressIndicator()
        progress.style = .spinning
        progress.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(progress)
        retryButton = NSButton(title: "Повторить", target: self, action: #selector(reloadPanel))
        retryButton.bezelStyle = .rounded
        retryButton.translatesAutoresizingMaskIntoConstraints = false
        retryButton.isHidden = true
        overlay.addSubview(retryButton)
        NSLayoutConstraint.activate([
            loading.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            loading.centerYAnchor.constraint(equalTo: overlay.centerYAnchor),
            loading.widthAnchor.constraint(lessThanOrEqualTo: overlay.widthAnchor, constant: -48),
            progress.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            progress.bottomAnchor.constraint(equalTo: loading.topAnchor, constant: -24),
            retryButton.centerXAnchor.constraint(equalTo: overlay.centerXAnchor),
            retryButton.topAnchor.constraint(equalTo: loading.bottomAnchor, constant: 24)
        ])
        progress.startAnimation(nil)
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.title = "lp·"
        statusItem.button?.toolTip = "Local Privacy · локальный шлюз"
        statusItem.menu = applicationMenu.copy() as? NSMenu
        if let resources = Bundle.main.resourceURL {
            selectionService = SelectionService(python: resources.appendingPathComponent("runtime/bin/python3.12"))
            NSApp.servicesProvider = selectionService
        }
        showWindow()
        startService()
    }

    @objc func showWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc func closeWindow() {
        window.close()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func startService(install: Bool = false) {
        guard !starting, let resources = Bundle.main.resourceURL else { return }
        starting = true
        if install {
            loading.stringValue = "Загружаем и проверяем GLiNER…"
            retryButton.isHidden = true
            progress.isHidden = false
            progress.startAnimation(nil)
        }
        DispatchQueue.global(qos: .userInitiated).async {
            let process = Process()
            process.executableURL = resources.appendingPathComponent("runtime/bin/python3.12")
            process.arguments = ["-B", "-m", "privacy_gateway.desktop", "--resources", resources.path]
            if install { process.arguments?.append("--install-model") }
            var environment = ProcessInfo.processInfo.environment
            environment.removeValue(forKey: "PYTHONHOME")
            environment.removeValue(forKey: "PYTHONPATH")
            environment.removeValue(forKey: "OPENAI_API_KEY")
            environment.removeValue(forKey: "ANTHROPIC_API_KEY")
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            process.environment = environment
            let output = Pipe()
            process.standardOutput = output
            process.standardError = FileHandle.nullDevice
            do {
                try process.run()
                let data = output.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                let result = try JSONSerialization.jsonObject(with: data) as? [String: String]
                DispatchQueue.main.async {
                    self.starting = false
                    if let address = result?["url"], let url = URL(string: address), process.terminationStatus == 0 {
                        self.openPanel(url)
                    } else {
                        self.startFailed(result?["error"] ?? "service_start_failed")
                    }
                }
            } catch {
                DispatchQueue.main.async { self.starting = false; self.startFailed("runtime_unavailable") }
            }
        }
    }

    func startFailed(_ reason: String) {
        overlay.isHidden = false
        progress.stopAnimation(nil)
        progress.isHidden = true
        retryButton.isHidden = false
        if reason == "model_install_required" || reason == "model_install_failed" {
            loading.stringValue = "Для локальной защиты нужна модель GLiNER"
            let prompt = NSAlert()
            prompt.messageText = reason == "model_install_failed" ? "Не удалось установить модель" : "Скачать модель GLiNER?"
            prompt.informativeText = "Local Privacy загрузит около 1,2 ГБ с Hugging Face и проверит файлы. На время установки потребуется около 2,5 ГБ. После установки модель работает на этом Mac без интернета. Текст запросов не отправляется при установке."
            prompt.addButton(withTitle: "Скачать модель")
            prompt.addButton(withTitle: "Позже")
            prompt.beginSheetModal(for: window) { answer in
                if answer == .alertFirstButtonReturn { self.startService(install: true) }
            }
            return
        }
        if reason == "model_integrity_failed" {
            loading.stringValue = "Модель повреждена. Переместите папку gliner-pii из каталога моделей и повторите запуск."
            let folder = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Local Privacy/models")
            let alert = NSAlert()
            alert.messageText = "Файлы модели не прошли проверку"
            alert.informativeText = "Переместите каталог gliner-pii в другое место и нажмите «Повторить». Приложение предложит скачать модель заново."
            alert.addButton(withTitle: "Открыть папку")
            alert.addButton(withTitle: "Закрыть")
            alert.beginSheetModal(for: window) { answer in
                if answer == .alertFirstButtonReturn { NSWorkspace.shared.open(folder) }
            }
            return
        }
        loading.stringValue = "Не удалось запустить сервис: " + reason
        loading.font = .systemFont(ofSize: 14)
        let alert = NSAlert()
        alert.messageText = "Local Privacy не запустился"
        alert.informativeText = "Код: \(reason). Проверьте, что порт 8765 свободен и системное хранилище паролей доступно. Затем откройте приложение снова."
        alert.addButton(withTitle: "Понятно")
        alert.beginSheetModal(for: window)
    }

    func openPanel(_ url: URL) {
        panelURL = url
        watchdog?.cancel()
        web?.stopLoading()
        overlay.isHidden = false
        loading.stringValue = "Открываем панель управления…"
        loading.font = .systemFont(ofSize: 20, weight: .medium)
        progress.isHidden = false
        progress.startAnimation(nil)
        retryButton.isHidden = true
        if web == nil {
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            web = WKWebView(frame: surface.bounds, configuration: configuration)
            web.translatesAutoresizingMaskIntoConstraints = false
            web.navigationDelegate = self
            surface.addSubview(web, positioned: .below, relativeTo: overlay)
            NSLayoutConstraint.activate([
                web.leadingAnchor.constraint(equalTo: surface.leadingAnchor),
                web.trailingAnchor.constraint(equalTo: surface.trailingAnchor),
                web.topAnchor.constraint(equalTo: surface.topAnchor),
                web.bottomAnchor.constraint(equalTo: surface.bottomAnchor)
            ])
        }
        surface.layoutSubtreeIfNeeded()
        var address = URLComponents(url: url, resolvingAgainstBaseURL: false)!
        address.queryItems = [URLQueryItem(name: "panel", value: UUID().uuidString)]
        web.load(URLRequest(url: address.url!, cachePolicy: .reloadIgnoringLocalCacheData))
        let pending = DispatchWorkItem { [weak self, weak web] in
            guard let self, let web, self.web === web, !self.overlay.isHidden else { return }
            self.panelFailed("Окно загружается дольше обычного. Нажмите «Повторить».")
        }
        watchdog = pending
        DispatchQueue.main.asyncAfter(deadline: .now() + 30, execute: pending)
    }

    @objc func reloadPanel() {
        recoveryAttempts = 0
        if let panelURL {
            openPanel(panelURL)
        } else {
            retryButton.isHidden = true
            loading.stringValue = "Запускаем локальную защиту…"
            progress.isHidden = false
            progress.startAnimation(nil)
            startService()
        }
    }

    func panelFailed(_ message: String) {
        watchdog?.cancel()
        overlay.isHidden = false
        progress.stopAnimation(nil)
        progress.isHidden = true
        loading.stringValue = message
        loading.font = .systemFont(ofSize: 16, weight: .medium)
        retryButton.isHidden = false
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView === web else { return }
        watchdog?.cancel()
        progress.stopAnimation(nil)
        overlay.isHidden = true
        surface.layoutSubtreeIfNeeded()
        web.needsDisplay = true
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        guard webView === web, (error as NSError).code != NSURLErrorCancelled else { return }
        panelFailed("Не удалось открыть панель. Код: \((error as NSError).code).")
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        self.webView(webView, didFailProvisionalNavigation: navigation, withError: error)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        guard webView === web else { return }
        if recoveryAttempts == 0, let panelURL {
            recoveryAttempts += 1
            openPanel(panelURL)
        } else {
            panelFailed("Панель была остановлена системой. Нажмите «Повторить».")
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        if url.scheme == "http" && url.host == panelURL?.host && url.port == panelURL?.port {
            decisionHandler(.allow)
        } else {
            if action.navigationType == .linkActivated && url.scheme == "https" { NSWorkspace.shared.open(url) }
            decisionHandler(.cancel)
        }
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
