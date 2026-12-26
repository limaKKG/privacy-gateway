const $ = id => document.getElementById(id);
const titles = {overview: "Обзор", connections: "Подключения", drafts: "Черновики Claude", privacy: "Приватность", quality: "Модели"};
const names = {codex: "Codex", claude: "Claude Code", claude_desktop: "Claude Desktop", chatgpt_chat: "ChatGPT Desktop", opencode: "OpenCode", api: "Своё приложение / API"};
const providers = {openai: "OpenAI", anthropic: "Anthropic"};
const errors = {
  login_start_failed: "Не удалось запустить вход. Проверьте, что официальный клиент установлен, и повторите попытку.",
  codex_restart_required: "Codex уже был запущен, когда изменились настройки. Завершите его через ⌘Q и снова нажмите «Открыть проект в Codex».",
  provider_not_configured: "Сначала добавьте API-ключ провайдера.",
  native_login_required: "Войдите через официальный клиент и выберите подписочный аккаунт.",
  account_check_failed: "Не удалось прочитать состояние входа. Откройте официальный клиент и проверьте аккаунт.",
  subscription_client_unsupported: "Для этого инструмента доступно подключение с API-ключом.",
  native_chat_unavailable: "Этот чат отправляет сообщения напрямую провайдеру.",
  subscription_api_key_conflict: "В клиенте одновременно задан API-ключ. Уберите его для работы по подписке.",
  authentication_mode_mismatch: "Режим авторизации не совпадает с подключением. Примените его настройки заново.",
  invalid_api_key: "Проверьте ключ: без пробелов и переводов строки.",
  provider_check_failed: "Провайдер отклонил проверку. Проверьте ключ и доступ к API.",
  provider_unreachable: "Не удалось связаться с провайдером.",
  invalid_model: "Введите идентификатор модели без пробелов.",
  invalid_name: "Введите название подключения.",
  client_already_connected: "Этот клиент уже подключён. Сначала отключите прежнее подключение.",
  already_connected: "Настройки уже применены.",
  configuration_changed_restore_blocked: "Файл клиента изменён после подключения. Автоматический откат остановлен, чтобы сохранить ваши изменения. Исходная копия хранится зашифрованно; используйте privacy-gateway restore-backup.",
  client_config_symlink: "Файл настроек — символическая ссылка. Автоматическая замена отключена.",
  invalid_client_configuration: "Не удалось разобрать существующие настройки клиента. Они не изменены.",
  disconnect_client_first: "Сначала отключите клиент и восстановите настройки.",
  local_connection_failed: "Локальная проверка не прошла. Убедитесь, что сервис работает.",
  gateway_busy: "Дождитесь завершения текущих запросов.",
  model_not_found: "Каталог модели не найден.",
  model_integrity_failed: "Проверка файлов не прошла. Заново получите полный комплект модели и повторите установку.",
  model_import_required: "В папке импорта нет полного комплекта файлов. Добавьте модель и обновите список.",
  model_download_failed: "Не удалось скачать модель. Проверьте подключение к интернету и попробуйте ещё раз.",
  model_login_required: "Для входа в Hugging Face выполните «hf auth login» в Терминале на этом Mac. Затем повторите загрузку.",
  model_access_denied: "У аккаунта Hugging Face нет доступа к модели. Запросите доступ у владельца.",
  model_source_invalid: "Проверьте настройки загрузки с Hugging Face. Можно установить модель из папки импорта.",
  model_release_unavailable: "Эта версия модели недоступна на Hugging Face. Проверьте доступ к ней или установите модель из папки импорта.",
  unsupported_model_source: "Обновите список моделей и выберите источник заново.",
  model_disk_full: "Для установки недостаточно места. Освободите место на диске и повторите попытку.",
  model_install_cancelled: "Установка отменена.",
  model_install_failed: "Установка не удалась. Проверьте свободное место и доступ к файлам.",
  model_remove_failed: "Не удалось удалить файлы модели. Проверьте права доступа и попробуйте ещё раз.",
  model_activation_failed: "Не удалось включить модель. Проверьте её файлы и повторите попытку.",
  model_confirmation_required: "Подтвердите включение экспериментальной модели.",
  model_not_installed: "Сначала установите модель.",
  active_model: "Чтобы удалить эту модель, сначала включите другую.",
  model_busy: "Дождитесь завершения операции с моделью.",
  model_unavailable: "Эта модель сейчас недоступна.",
  detector_loading: "Дождитесь запуска модели и повторите попытку.",
  detector_unavailable: "Проверка недоступна. Повторите запуск модели.",
  invalid_threshold: "Укажите порог распознавания от 0,01 до 0,99.",
  invalid_model_path: "Укажите полный путь к каталогу модели.",
  detector_start_failed: "Модель не загрузилась. Проверьте формат и целостность файлов.",
  address_request_expired: "Время ожидания истекло или решение уже принято. Адрес можно разрешить в следующем запросе.",
  address_policy_changed: "Правила изменились. Проверьте текст снова.",
  personal_policy_changed: "Правила приватности изменились во время проверки. Повторите запрос.",
  invalid_address_choice: "Выберите один из распознанных адресов.",
  invalid_search_area: "Введите название города, района или метро, до 90 символов, без номера дома.",
  private_search_area: "Выбранное название уже защищено в личном словаре.",
  transport_credential_in_payload: "В тексте оказался ключ самого шлюза или провайдера. Уберите его из сообщения.",
  invalid_private_literals: "До 200 значений, каждое от 2 до 256 символов.",
  keychain_unavailable: "Системное хранилище паролей недоступно.",
  client_not_installed: "Приложение не найдено на этом устройстве.",
  draft_expired: "Этот черновик удалён или срок хранения закончился. Подготовьте новый черновик.",
  draft_changed: "Черновик изменился. Проверьте его обновлённый текст.",
  draft_selection_required: "Выделите в проверенном тексте от 1 до 2048 символов.",
  draft_select_plain_text: "Выделите обычный текст за пределами готовых меток.",
  draft_edit_limit: "Слишком много совпадений. Выделите более длинный фрагмент.",
  draft_capacity: "Сохранено 16 черновиков. Удалите один из них, чтобы создать новый.",
  draft_opening: "Дождитесь открытия черновика в Claude.",
  draft_text_required: "Введите текст для обработки.",
  invalid_draft_text: "Текст содержит недопустимый символ.",
  draft_link_limit: "Для этого текста используйте копирование целиком.",
  draft_restore_limit: "Восстановленный ответ слишком длинный. Вставьте его частями.",
  draft_desktop_unavailable: "Открытие доступно в macOS. Скопируйте проверенный текст и вставьте в Claude.",
  draft_unverified_app: "Подпись установленного Claude не подтверждена. Вы можете скопировать проверенный текст.",
  draft_launch_failed: "Не удалось подтвердить открытие Claude. Проверьте окно Claude или скопируйте проверенный текст.",
  text_limit: "Текст превышает допустимый размер. Разделите его на части.",
  queue_full: "Приложение занято. Повторите через несколько секунд.",
  unknown_placeholder: "В исходном тексте есть метка другого сообщения. Замените её исходным значением и повторите проверку.",
  unauthorized: "Откройте панель из приложения Local Privacy.",
};
let token = new URLSearchParams(location.hash.slice(1)).get("token") || sessionStorage.getItem("local-privacy-access") || "";
if (token) sessionStorage.setItem("local-privacy-access", token);
history.replaceState(null, "", location.pathname);
let snapshot = null;
let inventory = {};
let inventoryRequest;
let toastTimer;
let statusRequest = 0;
let statusTimer;
let serviceState;
let currentPage = "overview";
let catalog = null;
let catalogTimer;
let catalogRequest = 0;
let pendingModel = null;
let catalogView;
let connectionView;
let providerView;

function el(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (key === "class") element.className = value;
    else if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
    else if (value !== false && value !== null) element.setAttribute(key, value);
  }
  for (const child of children.flat()) if (child !== null && child !== undefined) element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  return element;
}

function icon(name) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  const use = document.createElementNS(namespace, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function button(label, action, className = "button") {
  return el("button", {class: className, type: "button", onclick: async event => {
    const target = event.currentTarget;
    try {
      const result = action();
      if (result?.then) {
        target.disabled = true;
        await result;
      }
    } catch (error) { notify(error.message, true); }
    finally { target.disabled = target.classList.contains("requires-model") && serviceState !== "ready"; }
  }}, label);
}

function modelButton(...args) {
  const control = button(...args);
  control.classList.add("requires-model");
  control.disabled = serviceState !== "ready";
  return control;
}

function notify(message, error = false) {
  clearTimeout(toastTimer);
  if ($("modal").open) {
    $("modal-status").className = error ? "error-text" : "inline-note";
    $("modal-status").textContent = message;
    $("modal-status").hidden = false;
    return;
  }
  $("toast").textContent = message;
  $("toast").className = "toast" + (error ? " error" : "");
  toastTimer = setTimeout(() => $("toast").classList.add("hidden"), error ? 10000 : 5000);
}

async function api(path, method = "GET", body) {
  const bounded = ["/api/status", "/api/models", "/api/integrations", "/api/models/retry", "/api/onboarding"].includes(path);
  const response = await fetch(path, {
    method, headers: {"x-gateway-token": token, ...(body === undefined ? {} : {"content-type": "application/json"})},
    body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store",
    signal: bounded ? AbortSignal.timeout(8000) : undefined,
  });
  const data = await response.json();
  if (!response.ok) {
    const code = data.error?.code || "request_failed";
    if (response.status === 401) {
      closeModal();
      document.querySelector(".sidebar").inert = true;
      $("locked").classList.remove("hidden");
      $("content").classList.add("hidden");
      $("loading").classList.add("hidden");
    }
    throw Object.assign(new Error(errors[code] || "Не удалось выполнить действие. Повторите попытку."), {code});
  }
  return data;
}

function modal(title, ...children) {
  $("toast").classList.add("hidden");
  $("modal-status").hidden = true;
  $("modal-title").textContent = title;
  $("modal-body").replaceChildren(...children);
  if (!$("modal").open) $("modal").showModal();
  $("modal").scrollTop = 0;
  $("modal-body").querySelector("input:not([readonly]),select,button")?.focus({preventScroll: true});
}

function closeModal() { $("modal").close(); $("modal-body").replaceChildren(); }

function addressModal(title, request, approve, decline) {
  const picker = el("select", {id: "address-choice"}, ...Object.entries(request.options).map(([key,value]) => el("option", {value: key},value)));
  const preview = el("textarea", {id: "address-preview", rows: "5", readonly: "", spellcheck: "false"});
  const base = request.suffix && request.masked.endsWith(request.suffix) ? request.masked.slice(0, -request.suffix.length) : request.masked;
  const update = () => { preview.value = base.split(picker.value).join(request.options[picker.value]); };
  picker.addEventListener("change", update);
  update();
  modal(title, el("p", {}, request.destination), el("label", {for: "address-choice"}, "Адрес для этого запроса"), picker, el("label", {for: "address-preview"}, "Текст сообщения с выбранным адресом"), preview,
    el("div", {class: "modal-footer"}, button("Оставить скрытым", async () => { await decline(); closeModal(); }), button("Разрешить один раз", async () => { await approve(picker.value); closeModal(); }, "button primary")));
}

$("review-address").addEventListener("click", async () => {
  try {
    const result = await api("/api/privacy/address-requests");
    const item = result.requests[0];
    if (!item) { await refresh(); notify("Запросов, ожидающих решения, нет."); return; }
    const decide = async choice => { await api("/api/privacy/address-requests/" + item.id, "POST", {choice}); await refresh(); };
    addressModal("Передать точный адрес?", {...item, destination: item.name + " · " + providers[item.provider] + ". Решение касается последнего сообщения этого запроса."}, decide, () => decide(null));
  } catch (error) { notify(error.message, true); }
});

async function page(name) {
  currentPage = name;
  document.querySelectorAll(".page").forEach(x => x.classList.toggle("hidden", x.id !== "page-" + name));
  document.querySelectorAll(".nav").forEach(x => {
    x.classList.toggle("active", x.dataset.page === name);
    if (x.dataset.page === name) x.setAttribute("aria-current", "page");
    else x.removeAttribute("aria-current");
  });
  document.title = titles[name] + " · Local Privacy";
  const heading = $("page-" + name).querySelector("h1");
  heading.tabIndex = -1;
  heading.focus({preventScroll: true});
  window.scrollTo(0, 0);
  if (name === "quality") await loadCatalog();
  if (name === "drafts") await showDrafts();
  if (name === "privacy") {
    const value = await api("/api/privacy");
    $("private-literals").value = value.private_literals.join("\n");
    for (const box of document.querySelectorAll("#personal-categories input")) {
      box.checked = value.personal_policy.categories.includes(box.value);
    }
    $("nearby-area").value = value.personal_policy.nearby_area;
    $("ask-address").checked = value.personal_policy.ask_address;
    $("session-retention").textContent = Math.round(value.session_ttl / 3600) + " ч";
    await loadService();
  }
}

async function loadService() {
  const service = await api("/api/service");
  $("background-card").classList.toggle("hidden", !service.installed);
  $("toggle-autostart").disabled = !service.installed;
  $("toggle-autostart").dataset.enabled = String(service.autostart);
  $("toggle-autostart").textContent = service.autostart ? "Отключить автозапуск" : "Включить автозапуск";
}

function empty(title, description, glyph = "link") {
  return el("div", {class: "empty-state"}, icon(glyph), el("strong", {}, title), el("p", {}, description));
}

function connectionState(c) {
  if (c.installation === "configuration_changed") return "Настройки изменены";
  if (c.installation === "not_installed" && !["api", "claude_desktop"].includes(c.client)) return "Не подключено";
  if (c.auth_mode !== "subscription" && !snapshot.providers[c.provider].configured) return "Нужен API-ключ";
  if (c.last_reply) return "Получен ответ";
  if (c.installation === "installed") return "Настройки применены";
  return c.last_seen ? "Доступ проверен" : "Готово к настройке";
}

function overviewRow(c) {
  const summary = el("span", {class: "row-copy"}, el("strong", {}, c.name),
    el("small", {}, providers[c.provider] + " · " + (c.auth_mode === "subscription" ? "Подписка" : "API")));
  const row = button([el("span", {class: "tile"}, icon("link")), summary, stateBadge(c), icon("right")], async () => {
    await page("connections");
    const card = $("connection-" + c.id);
    card.focus({preventScroll: true});
    card.scrollIntoView({block: "center"});
  }, "row");
  return row;
}

function stateBadge(c) {
  const state = connectionState(c);
  const attention = ["Нужен API-ключ", "Настройки изменены", "Не подключено"].includes(state);
  return el("span", {class: "pill" + (attention ? " warn" : "")}, state);
}

function modelChangesBlocked() {
  return ["offline", "loading", "maintenance"].includes(serviceState);
}

function renderService(state) {
  const ready = state === "ready";
  if (state !== serviceState) {
    serviceState = state;
    document.querySelectorAll(".requires-model").forEach(control => control.disabled = !ready);
  }
  const failed = state === "unavailable" && snapshot.startup_error;
  const [caption, message] = {
    ready: ["Сервис работает", ""],
    loading: ["Запуск модели…", "Запускаем модель на этом Mac. Проверка текста пока недоступна."],
    maintenance: ["Обновление модели", "Обновляем модель. Проверка текста временно приостановлена."],
    unavailable: ["Проверка недоступна", failed ? "Модель не запустилась. Проверка текста недоступна." :
      "Проверка недоступна. Включите модель заново в разделе «Модели»."],
    offline: ["Нет связи с сервисом", "Нет связи с Local Privacy. Проверьте, что приложение запущено на этом Mac."],
  }[state];
  const error = state === "unavailable" || state === "offline";
  $("service-dot").className = "status-dot" + (ready ? " ready" : error ? " error" : "");
  if ($("service-caption").textContent !== caption) $("service-caption").textContent = caption;
  $("model-notice").hidden = ready;
  $("model-notice").classList.toggle("error", error);
  if ($("model-message").textContent !== message) $("model-message").textContent = message;
  $("retry-startup").hidden = !(failed || state === "offline");
  $("detector-choice").disabled = $("custom-model").disabled = modelChangesBlocked();
  renderModelName();
  if (catalog) renderCatalog();
}

function render() {
  const data = snapshot;
  const connected = data.connections.length > 0;
  const welcome = !connected && !data.onboarding_complete;
  $("address-notice").classList.toggle("hidden", !data.address_requests);
  $("connection-count").hidden = !connected;
  $("connection-count").textContent = data.connections.length;
  $("intro").hidden = !welcome;
  $("overview-empty").hidden = connected || welcome;
  $("intro-drafts").hidden = connected;
  $("overview-connected").hidden = !connected;
  $("add-connection").hidden = welcome;
  $("new-connection").hidden = !connected;
  $("activity-section").hidden = !(connected || data.recent.length || data.inflight);
  $("active-requests").textContent = data.inflight ? "В обработке · " + data.inflight : "";
  const providerKey = JSON.stringify(data.providers);
  if (providerView !== providerKey) {
    providerView = providerKey;
    $("providers-list").replaceChildren(...Object.entries(providers).map(([id, name]) => {
      const account = data.providers[id];
      const status = account.verified_at ? "Ключ проверен" : account.configured ? "Ключ сохранён без проверки" : "Ключ не добавлен";
      return el("article", {class: "card provider-card"}, el("span", {class: "tile"}, icon("key")),
        el("div", {}, el("h3", {}, name), el("p", {}, status)),
        button(account.configured ? "Управлять" : "Добавить ключ", () => providerModal(id)));
    }));
  }
  const activity = [...data.recent].reverse().map(x => {
    const labels = {completed: "Заменено фрагментов · " + x.replacements, route_check: "Проверка из чата прошла", route_check_count: "Подсчёт для проверки из чата"};
    const label = labels[x.result];
    return el("div", {class: "activity-row"}, el("strong", {}, providers[x.provider]),
      el("span", {class: "activity-result" + (label ? "" : " failed")}, label || errors[x.result] || "Запрос остановлен"),
      el("code", {}, x.request_id), el("span", {class: "muted"}, x.elapsed_ms + " мс"));
  });
  $("activity").replaceChildren(...(activity.length ? activity : [empty("Пока нет запросов", "После первого запроса здесь появится результат проверки.", "activity")]));
  const connectionKey = JSON.stringify([data.connections, providerKey, inventory]);
  if (connectionKey !== connectionView) {
    connectionView = connectionKey;
    $("overview-list").replaceChildren(...data.connections.slice(0, 4).map(overviewRow));
    $("connections-list").replaceChildren(...(connected ? data.connections.map(connectionCard) :
      [el("div", {class: "card wide-empty"}, empty("Подключите приложение", "Для Codex и Claude Code достаточно подписки."),
        button([icon("add"), "Подключить"], connectionModal, "button primary"))]));
  }
  $("model-details").textContent = [data.device?.toUpperCase(), data.model ? "Порог GLiNER " + data.threshold : null].filter(Boolean).join(" · ");
  const choice = $("detector-choice");
  choice.classList.toggle("hidden", !data.model);
  const current = JSON.stringify([data.model, data.threshold, data.mmbert_path]);
  if (choice.dataset.current !== current) {
    choice.dataset.current = current;
    $("model-path").value = data.model || "";
    $("model-threshold").value = data.threshold;
    $("detector-mode").value = data.mmbert_path ? "hybrid" : "standard";
    $("mmbert-path").value = data.mmbert_path || data.mmbert_suggestion || "";
    $("mmbert-options").classList.toggle("hidden", !data.mmbert_path);
  }
}

function formatNumber(value) {
  return value.toLocaleString("ru-RU", {maximumFractionDigits: 2});
}

function formatSize(bytes) {
  if (bytes == null || !Number.isFinite(bytes)) return "";
  const unit = bytes >= 1e9 ? 3 : bytes >= 1e6 ? 2 : bytes >= 1e3 ? 1 : 0;
  const size = bytes / (1000 ** unit);
  return formatNumber(size >= 10 ? Math.round(size) : Math.round(size * 10) / 10) + " " + ["Б", "КБ", "МБ", "ГБ"][unit];
}

function modelBusy(job) {
  return ["downloading", "cancelling", "activating"].includes(job?.state);
}

function renderModelName() {
  if (!snapshot) return;
  const active = catalog?.models.find(model => model.id === snapshot.active_model_id);
  const rules = snapshot.detector === "rules" || snapshot.active_model_id === "rules";
  const fallback = rules ? "Только правила" :
    !snapshot.active_model_id || snapshot.active_model_id === "gliner" ? "Стандартная" : "Уточняем модель…";
  const name = snapshot.mmbert_path ? "Своя настройка" : active?.name || fallback;
  const state = serviceState !== "ready" ? $("service-caption").textContent :
    active?.experimental || snapshot.mmbert_path ? "Эксперимент" : "";
  const description = [name, state].filter(Boolean).join(" · ");
  $("intro-model").textContent = rules ? "Только правила" : "Стандартная модель уже установлена";
  $("models-lead").textContent = rules ? "Выберите модель для проверки текста на этом Mac." :
    "Стандартная модель установлена. Остальные можно добавить по желанию.";
  $("overview-model-name").textContent = description;
  $("privacy-model-name").textContent = description;
}

function modelAction(model, action, label, glyph, style = "button") {
  const control = button([glyph ? icon(glyph) : null, label], () => {
    if (action === "remove") {
      modal("Удалить модель «" + model.name + "»?",
        el("p", {}, "Чтобы снова её использовать, понадобится повторная установка."),
        el("div", {class: "modal-footer"}, button("Отмена", closeModal), button("Удалить модель", () => changeModel(model, action), "button danger")));
    } else if (action === "activate" && model.experimental) {
      modal("Включить модель «" + model.name + "»?",
        el("p", {}, "Новые запросы будет проверять экспериментальная модель."),
        el("p", {class: "inline-note caution"}, model.warning || "Она может пропускать чувствительные данные и скрывать лишний текст."),
        el("div", {class: "modal-footer"}, button("Отмена", closeModal), button("Включить модель", () => changeModel(model, action, {confirm: true}), "button primary")));
    } else {
      return changeModel(model, action, action === "install" ? {source: model.source} : {});
    }
  }, style);
  control.dataset.modelAction = action;
  control.setAttribute("aria-label", (label || "Удалить") + " " + model.name);
  if (!label) control.title = control.getAttribute("aria-label");
  control.disabled = modelChangesBlocked() || !!pendingModel || (modelBusy(catalog.job) && action !== "cancel");
  return control;
}

function modelControls(model, job) {
  const local = model.source === "local";
  if (pendingModel?.id === model.id) return el("span", {class: "muted"}, "Подождите…");
  if (job?.state === "downloading") return modelAction(model, "cancel", "Отменить", "close");
  if (job?.state === "cancelling") return el("span", {class: "muted"}, "Отменяем…");
  if (job?.state === "activating") return el("span", {class: "muted"}, "Включаем…");
  if (catalog.active_id === "rules") return el("span", {class: "unavailable"}, "Отключена");
  if (model.active && serviceState !== "ready") {
    if (serviceState === "unavailable" && !snapshot.startup_error) return modelAction(model, "activate", "Повторить", "refresh");
    const status = {loading: "Запуск…", maintenance: "Обновление…", offline: "Нет связи", unavailable: "Недоступна"};
    return el("span", {class: "unavailable"}, status[serviceState]);
  }
  if (model.active) return el("span", {class: "current-model"}, icon("check"), "Активна");
  const retry = job?.state === "failed" || job?.state === "cancelled";
  if (model.incomplete) return modelAction(model, "remove", "Удалить неполный пакет", "trash", "button danger");
  if (model.installed) return [
    modelAction(model, "activate", retry ? "Повторить" : "Включить", retry ? "refresh" : null, "button accent"),
    model.id === "gliner" ? null : modelAction(model, "remove", "", "trash", "icon-button remove-model"),
  ];
  if (!model.available || !model.source) return button(["Недоступна", icon("info")], () => modelInfo(model), "unavailable");
  if (retry && (!job.source || job.source === model.source)) return modelAction(model, "install", "Повторить", "refresh");
  return modelAction(model, "install", local ? "Установить" : "Скачать", local ? "folder" : "download");
}

function canChooseDownload(model) {
  return catalog.active_id !== "rules" && model?.available && !model.active && !model.installed &&
    !model.incomplete && model.local_available && model.remote_available;
}

function modelInfo(model) {
  const info = [model.description, [model.technical_name, formatSize(model.size_bytes)].filter(Boolean).join(" · ")];
  if (catalog.active_id === "rules") info.push("Сейчас действуют только правила. Модели отключены.");
  else if (model.active && serviceState !== "ready") info.push($("model-message").textContent);
  else if (model.active) info.push("Сейчас проверяет ваши запросы.");
  else if (model.installed) info.push("Модель установлена. Выберите «Включить», чтобы использовать её.");
  else if (model.incomplete) info.push("Удалите неполный пакет и повторите установку.");
  else if (!model.available || !model.source) info.push("Скачать модель пока нельзя. Если файлы уже у вас, поместите их в папку импорта и обновите список.");
  else {
    info.push(model.source === "local" ? "Файлы уже на этом Mac. Модель можно установить без интернета." :
      "Приложение скачает файлы с Hugging Face и проверит их. После установки включите модель отдельно.");
    if (model.remote_available && model.private) info.push("Для скачивания нужен аккаунт Hugging Face с доступом к модели.");
  }
  const footer = el("div", {class: "modal-footer"}, button("Закрыть", closeModal));
  if (canChooseDownload(model)) {
    const download = button([icon("download"), "Скачать с Hugging Face"],
      () => changeModel(model, "install", {source: "remote"}), "button accent");
    download.id = "hub-download";
    download.dataset.model = model.id;
    download.disabled = modelChangesBlocked() || !!pendingModel || modelBusy(catalog.job);
    footer.append(download);
  }
  modal(model.name, ...info.filter(Boolean).map(text => el("p", {}, text)),
    model.warning ? el("p", {class: "inline-note caution"}, model.warning) : "", footer);
}

const metricColumns = [
  {key: "latency_ms", label: "Время"},
  {key: "missed", label: "Пропуски", totalKey: "total"},
  {key: "clean_changed", label: "Лишние замены", totalKey: "clean_total"},
];

function modelMetric(model, {key, label, totalKey, highest}) {
  const value = model[key];
  const missing = value == null;
  const number = missing ? "—" : formatNumber(value);
  const unit = missing ? "" : !totalKey ? " мс" : model[totalKey] != null ? " из " + formatNumber(model[totalKey]) : "";
  return el("td", {class: "model-metric"},
    el("span", {class: "metric-heading", "aria-hidden": "true"}, label),
    el("span", {class: "metric-number", title: missing ? "Нет данных" : null},
      el("strong", {}, number), unit),
    !missing && highest > 0 ? el("meter", {min: 0, max: highest, value, "aria-hidden": "true"}) : null);
}

function modelRow(model, columns) {
  const job = catalog.job?.id === model.id ? catalog.job : null;
  const details = button([model.name, icon("info")], () => modelInfo(model), "model-info");
  details.setAttribute("aria-label", "Подробнее о модели " + model.name);
  details.title = "О модели " + model.name;
  const installed = model.incomplete ? "Не все файлы на месте" : model.installed && !model.active ? "Установлена" : "";
  const meta = [formatSize(model.size_bytes), installed].filter(Boolean);
  const glyph = {gliner: "shield", s04: "inspect", r05: "feather", t01: "flash"}[model.id] || "model";
  const warning = model.caution || (model.active ? model.warning : null);
  const summary = el("div", {class: "model-summary"},
    el("span", {class: "model-icon"}, icon(glyph)),
    el("div", {class: "model-copy"}, details,
      model.experimental ? el("span", {class: "experimental"}, "Эксперимент") : null,
      el("p", {}, model.description),
      warning ? el("p", {class: "model-warning"}, warning) : null,
      meta.length ? el("span", {class: "model-meta"}, meta.join(" · ")) : null));
  return el("tr", {class: "model-row" + (model.active && serviceState === "ready" ? " active-model" : ""), "data-model-id": model.id},
    el("th", {scope: "row"}, summary),
    columns.map(column => modelMetric(model, column)),
    el("td", {class: "model-control"}, el("div", {class: "model-actions"}, modelControls(model, job))));
}

function modelJobRow(job, model, columns) {
  const cell = el("td", {colspan: columns.length + 2});
  if (job.state === "failed") {
    cell.append(el("span", {class: "job-error", role: "alert"}, errors[job.error] || "Операция не удалась. Проверьте файлы модели и повторите попытку."));
  } else if (job.state === "cancelled") {
    cell.append(el("span", {role: "status"}, "Установка отменена."));
  } else if (job.state === "complete") {
    if (model.active || !model.installed) return null;
    cell.append(el("span", {role: "status"}, "Модель готова. Нажмите «Включить»."));
  } else {
    const title = job.state === "cancelling" ? "Отмена установки" : job.state === "activating" ? "Подготовка модели" :
      (job.source ?? model.source) === "local" ? "Импорт файлов" : "Загрузка модели";
    cell.append(el("div", {class: "progress-label"}, el("span", {role: "status"}, title), el("span", {id: "job-progress-value"})),
      el("progress", {id: "job-progress", "aria-label": title + " " + model.name}));
  }
  return el("tr", {class: "model-job"}, cell);
}

function modelProgress(job) {
  const badge = $("model-indicator");
  badge.hidden = !modelBusy(job);
  if (!modelBusy(job)) return;
  const bar = $("job-progress");
  const known = job.total > 0 && job.state === "downloading";
  const percent = known ? Math.min(100, Math.floor(100 * job.received / job.total)) + "%" : "";
  badge.textContent = percent || "…";
  if (!bar || job.state !== "downloading") return;
  if (known) {
    bar.max = job.total;
    bar.value = job.received;
  } else bar.removeAttribute("value");
  const transferred = formatSize(job.received);
  $("job-progress-value").textContent = known ? transferred + " из " + formatSize(job.total) + " · " + percent : transferred;
}

function renderCatalog() {
  if (!catalog) return;
  const {models, job, notice} = catalog;
  const compare = $("compare-models").getAttribute("aria-expanded") === "true";
  const key = JSON.stringify([catalog.active_id, models, notice, job?.id, job?.state, job?.source, job?.error, pendingModel, serviceState, snapshot?.startup_error, compare]);
  if (catalogView !== key) {
    const download = $("hub-download");
    if (download) {
      const current = models.find(model => model.id === download.dataset.model);
      download.disabled = modelChangesBlocked() || !!pendingModel || modelBusy(job) || !canChooseDownload(current);
    }
    const row = document.activeElement?.closest("[data-model-id]");
    const action = document.activeElement?.dataset.modelAction;
    const available = metricColumns.filter(({key}) => models.some(model => model[key] != null));
    const columns = compare ? available.map(column => ({...column, highest: Math.max(...models.map(model => model[column.key] ?? 0))})) : [];
    const labels = ["Модель", ...columns.map(column => column.label), "На этом Mac"];
    const table = el("table", {class: "model-table" + (columns.length ? "" : " compact"),
      "aria-label": columns.length ? "Сравнение моделей" : "Модели", "aria-describedby": columns.length ? "measurement-note" : null},
      el("thead", {}, el("tr", {}, labels.map(label => el("th", {scope: "col"}, label)))));
    for (const model of models) {
      table.append(el("tbody", {}, modelRow(model, columns), job?.id === model.id ? modelJobRow(job, model, columns) : null));
    }
    $("catalog-note").textContent = notice || "";
    $("catalog").replaceChildren(models.length ? el("div", {class: "card rows"}, table) :
      empty("Список моделей пуст", "Обновите список, чтобы проверить доступность моделей.", "model"));
    $("measurement-note").hidden = !columns.length;
    $("comparison-footer").hidden = !available.length;
    $("comparison-label").textContent = columns.length ? "Скрыть цифры" : "Сравнить в цифрах";
    const updated = row && [...table.rows].find(item => item.dataset.modelId === row.dataset.modelId);
    if (updated) {
      const next = [...updated.querySelectorAll("button")].find(control => control.dataset.modelAction === action && !control.disabled);
      (next || updated.querySelector(".model-info")).focus({preventScroll: true});
    }
    catalogView = key;
    renderModelName();
  }
  modelProgress(job);
}

async function loadCatalog(manual = false) {
  if (pendingModel) return;
  clearTimeout(catalogTimer);
  const request = ++catalogRequest;
  if (manual) $("reload-models").disabled = true;
  try {
    const data = await api("/api/models");
    if (request !== catalogRequest) return;
    const previous = catalog;
    catalog = data;
    if (manual || $("catalog-error").dataset.connection) {
      $("catalog-error").replaceChildren();
      delete $("catalog-error").dataset.connection;
    }
    renderCatalog();
    if (previous && previous.active_id !== data.active_id) {
      await refresh();
      const model = data.models.find(item => item.active);
      if (model && serviceState === "ready") notify("Включена модель «" + model.name + "».");
    }
    if (manual) notify("Список моделей обновлён.");
  } catch (error) {
    if (request !== catalogRequest || error.code === "unauthorized") return;
    const status = $("catalog-error");
    status.dataset.connection = "true";
    status.replaceChildren(el("span", {}, catalog ? "Не удалось обновить состояние моделей. Показаны последние данные." : "Не удалось загрузить список моделей."),
      button("Повторить", () => loadCatalog(true)));
    if (!catalog) $("catalog").replaceChildren();
  } finally {
    if (request === catalogRequest) {
      $("reload-models").disabled = false;
      if (modelBusy(catalog?.job) || currentPage === "quality") {
        catalogTimer = setTimeout(() => loadCatalog(), modelBusy(catalog?.job) ? 750 : 10000);
      }
    }
  }
}

async function changeModel(model, action, options = {}) {
  if (pendingModel) return;
  if (modelChangesBlocked()) { notify($("model-message").textContent, true); return; }
  if ($("modal").open) closeModal();
  clearTimeout(catalogTimer);
  ++catalogRequest;
  pendingModel = {id: model.id, action};
  $("reload-models").disabled = true;
  $("catalog-error").replaceChildren();
  delete $("catalog-error").dataset.connection;
  renderCatalog();
  try {
    const result = await api("/api/models/" + encodeURIComponent(model.id) + "/" + action, "POST", options);
    if (result?.models && result.active_id === catalog.active_id) catalog = result;
    if (action === "remove") notify("Модель «" + model.name + "» удалена с Mac.");
  } catch (error) {
    const message = errors[error.code] || "Не удалось выполнить действие. Повторите попытку.";
    $("catalog-error").textContent = message;
    const rect = $("catalog-error").getBoundingClientRect();
    if (currentPage !== "quality" || rect.top < 0 || rect.bottom > window.innerHeight) notify(message, true);
  } finally {
    pendingModel = null;
    renderCatalog();
    await loadCatalog();
  }
}

function clientName(client) {
  return client === "codex_desktop" ? "Codex · локальный Desktop" : names[client] || client;
}

function codexProjectButton(c) {
  return modelButton("Открыть проект в Codex", async () => {
    const result = await api("/api/connections/" + c.id + "/launch", "POST", {desktop: true});
    if (result.opened && $("modal").open) closeModal();
  }, "button primary");
}

async function checkInChat(c) {
  const check = await api("/api/connections/" + c.id + "/route-check", "POST");
  const prompt = el("input", {readonly: "", id: "route-prompt", value: check.prompt, spellcheck: "false"});
  const progress = el("p", {id: "route-progress", class: "inline-note", role: "status",
    "data-connection": c.id, "data-id": check.id, "data-expires": Date.now() + check.expires_in * 1000},
    "Ожидаем сообщение в течение пяти минут.");
  modal("Проверить в чате", el("p", {}, "Отправьте эту строку в новом чате. Адрес вымышленный. При прямом подключении провайдер увидит строку целиком."),
    el("label", {for: "route-prompt"}, "Тестовое сообщение"), prompt, progress,
    el("div", {class: "modal-footer"}, button("Закрыть", closeModal),
      button("Скопировать строку", async () => {
        prompt.select();
        await navigator.clipboard.writeText(check.prompt);
        notify("Тестовая строка скопирована.");
      }, "button primary")));
}

function renderRouteCheck(connections) {
  const progress = $("route-progress");
  if (!progress) return;
  const current = connections.find(c => c.id === progress.dataset.connection)?.route_check;
  if (current?.id === progress.dataset.id && current.received_at) {
    progress.textContent = "Проверка прошла. Тестовый адрес скрыт.";
  } else if (Date.now() >= Number(progress.dataset.expires)) {
    progress.textContent = "Время вышло. Проверьте подключение и повторите попытку.";
  }
}

function connectionCard(c) {
  const installed = c.installation === "installed";
  const actions = [];
  const management = [];
  const codexDesktop = ["codex", "codex_desktop"].includes(c.client) && inventory.codex_desktop?.installed;
  if (c.client === "api") actions.push(button("Параметры API", () => credentials(c)));
  else if (c.client === "claude_desktop") actions.push(button("Настроить Claude", () => desktopModal(c)));
  else if (!installed && c.installation !== "configuration_changed") {
    actions.push(button("Подключить", () => installModal(c), "button primary"));
  }
  if (installed && codexDesktop) actions.push(codexProjectButton(c));
  if (installed && c.client !== "codex_desktop" && (c.client !== "codex" || inventory.codex?.installed)) {
    const launch = modelButton(c.client === "codex" ? "Открыть в терминале" : "Открыть", async () => {
      await api("/api/connections/" + c.id + "/launch", "POST");
      notify("Начните новую беседу в приложении.");
    });
    (codexDesktop ? management : actions).push(launch);
  }
  if (installed && c.auth_mode === "subscription") actions.push(button("Аккаунт и вход", () => accountModal(c)));
  if (["codex", "codex_desktop", "claude", "claude_desktop"].includes(c.client)) {
    management.push(modelButton("Проверить в чате", () => checkInChat(c)));
  }
  management.push(button("Проверить связь", async () => {
    await api("/api/connections/" + c.id + "/check", "POST");
    notify("Локальная связь работает. Облако не проверялось.");
    await refresh();
  }));
  if (c.installation !== "not_installed") management.push(button("Отключить", async () => {
    await api("/api/connections/" + c.id + "/uninstall", "POST");
    notify("Исходные настройки восстановлены.");
    await refresh();
  }, "button secondary"));
  management.push(button("Удалить", () => {
    modal("Удалить подключение?", el("p", {}, "Локальный ключ и сохранённые замены будут удалены."),
      el("div", {class: "modal-footer"}, button("Отмена", closeModal), button("Удалить", async () => {
        await api("/api/connections/" + c.id, "DELETE");
        closeModal();
        await refresh();
      }, "button danger")));
  }, "text-button"));
  const received = c.route_check?.received_at;
  const receipt = received ? el("p", {class: "hint"}, "Последняя проверка в чате · " + new Date(received * 1000).toLocaleString("ru-RU")) : null;
  const info = [clientName(c.client), c.model === "auto" ? "Модель выбирается в приложении" : c.model,
    c.profile === "contacts" ? "Личные данные и секреты" : "Также организации и пути"].join(" · ");
  const id = "connection-" + c.id;
  const details = el("details", {class: "connection-options", open: !!$(id)?.querySelector("details")?.open},
    el("summary", {}, "Проверка и управление"), el("p", {class: "connection-meta"}, info), receipt,
    el("div", {class: "actions"}, management));
  return el("article", {class: "card connection-card", id, tabindex: "-1"},
    el("div", {class: "card-top"},
      el("div", {}, el("h3", {}, c.name), el("span", {class: "provider-name"},
        providers[c.provider] + (c.auth_mode === "subscription" ? " · Подписка" : " · API"))),
      stateBadge(c)),
    actions.length ? el("div", {class: "actions"}, actions) : null, details);
}

function providerModal(provider) {
  const status = snapshot.providers[provider];
  const input = el("input", {id: "provider-key", type: "password", autocomplete: "off", spellcheck: "false", placeholder: "Вставьте API-ключ"});
  const form = el("form", {}, el("p", {}, "Ключ хранится на этом Mac в зашифрованном виде."), el("label", {for: "provider-key"}, "API-ключ " + providers[provider]), input);
  const save = el("button", {type: "submit", class: "button primary"}, status.configured ? "Заменить ключ" : "Сохранить ключ");
  form.append(el("div", {class: "modal-footer"}, save));
  form.addEventListener("submit", async event => {
    event.preventDefault(); save.disabled = true;
    try { await api("/api/providers/" + provider, "PUT", {key: input.value.trim()}); input.value = ""; closeModal(); await refresh(); notify("Ключ сохранён. Облачная проверка не выполнялась."); }
    catch (error) { notify(error.message, true); } finally { save.disabled = false; }
  });
  if (status.configured) form.append(el("div", {class: "actions"}, modelButton("Проверить ключ и получить модели", async () => { await api("/api/providers/" + provider + "/check", "POST"); await refresh(); closeModal(); notify("Ключ проверен через каталог моделей. Генерация не выполнялась."); }), button("Удалить ключ", async () => { await api("/api/providers/" + provider, "DELETE"); closeModal(); await refresh(); }, "text-button")), el("p", {class: "hint"}, "Проверка обращается к облачному каталогу моделей. Тексты не отправляются."));
  modal(providers[provider], form);
}

async function loadInventory() {
  if (inventory.codex_desktop) return;
  inventoryRequest ??= api("/api/integrations").then(data => { inventory = data; }).catch(() => { inventoryRequest = null; });
  await inventoryRequest;
}

function connectionModal() {
  if (!snapshot) { notify("Подождите подключения к локальному сервису."); return; }
  const client = el("select", {id: "client-choice"}, ...Object.entries(names).map(([id, name]) => el("option", {value: id}, name)));
  client.value = "codex";
  const provider = el("select", {id: "provider-choice"}, ...Object.entries(providers).map(([id, name]) => el("option", {value: id}, name)));
  const name = el("input", {id: "connection-name", value: "Мой Codex", maxlength: "80", required: ""});
  const model = el("input", {id: "connection-model", list: "model-options", required: "", placeholder: "Идентификатор модели"});
  const options = el("datalist", {id: "model-options"});
  const profile = el("select", {id: "profile-choice"}, el("option", {value: "contacts"}, "Личные данные и секреты"), el("option", {value: "project"}, "Также организации и пути"));
  const installed = el("p", {class: "hint"});
  const authMode = el("select", {id: "auth-choice"});
  const accessHint = el("p", {class: "inline-note", id: "access-hint", "aria-live": "polite"});
  const modelLabel = el("label", {for: "connection-model"});
  const modelHint = el("p", {class: "hint"});
  const providerFields = el("div", {}, el("label", {for: "provider-choice"}, "Провайдер"), provider);
  const modelFields = el("div", {}, modelLabel, model, options, modelHint);
  const optional = el("details", {class: "connection-options"}, el("summary", {}, "Задать облачную модель"));
  const connectionFields = el("div", {}, el("label", {for: "connection-name"}, "Название"), name,
    providerFields, el("label", {for: "profile-choice"}, "Что скрывать"), profile, optional);
  const draftsLink = button("Перейти к черновикам Claude", () => { closeModal(); return page("drafts"); }, "button primary");
  const submit = el("button", {class: "button primary", type: "submit"}, "Создать подключение");
  const accessChanged = () => {
    model.value = "";
    optional.open = false;
    const unavailable = authMode.value === "unavailable";
    connectionFields.hidden = unavailable;
    name.required = !unavailable;
    draftsLink.hidden = !unavailable || client.value !== "claude_desktop";
    submit.hidden = !draftsLink.hidden;
    submit.disabled = unavailable;
    submit.textContent = unavailable ? "Подключение недоступно" : "Создать подключение";
    const subscription = authMode.value === "subscription";
    model.required = !subscription && !unavailable;
    optional.hidden = !subscription;
    (subscription ? optional : connectionFields).append(modelFields);
    model.placeholder = subscription ? "Выбор в приложении" : "Идентификатор модели";
    modelLabel.textContent = subscription ? "Облачная модель" : "Модель API";
    modelHint.textContent = subscription ? "Оставьте пустым, чтобы выбирать модель в приложении." : "После проверки ключа можно выбрать из списка.";
    if (client.value === "chatgpt_chat") accessHint.textContent = "Этот чат отправляет текст напрямую. Перед отправкой выделите его и выберите «Службы → Скрыть данные в выделении».";
    else if (unavailable) accessHint.textContent = "По подписке чат отправляет текст напрямую. Проверьте сообщение в черновиках или используйте API для автоматической проверки.";
    else if (client.value === "claude_desktop") accessHint.textContent = "После импорта настроек Claude запросы будут оплачиваться по API.";
    else if (client.value === "codex") accessHint.textContent = (subscription ? "Вход через ChatGPT. " : "Оплата по API. ") + "Проверяем только локальные проекты Codex и терминал. Обычный чат и Codex Cloud работают напрямую.";
    else if (subscription) accessHint.textContent = "Используем ваш вход в Claude Code на этом Mac.";
    else accessHint.textContent = "Понадобится API-ключ. Запросы оплачиваются отдельно.";
  };
  const modelChoices = () => { options.replaceChildren(...snapshot.providers[provider.value].models.map(x => el("option", {value: x}))); model.value = ""; };
  const showInstallation = () => {
    const item = client.value === "codex" && inventory.codex_desktop?.installed ? inventory.codex_desktop : inventory[client.value];
    installed.hidden = client.value === "chatgpt_chat" || client.value === "api" || item?.installed !== false;
    installed.textContent = "Приложение не найдено. Настройки можно подготовить заранее.";
  };
  loadInventory().then(showInstallation);
  const change = () => {
    const fixed = ["codex", "chatgpt_chat"].includes(client.value) ? "openai" : client.value.startsWith("claude") ? "anthropic" : null;
    provider.disabled = !!fixed;
    providerFields.hidden = !!fixed;
    if (fixed) provider.value = fixed;
    name.value = client.value === "api" ? "Мой API-клиент" : client.value === "codex" ? "Мой Codex" : "Мой " + names[client.value].split(" · ")[0];
    showInstallation();
    const modes = [];
    if (["chatgpt_chat", "claude_desktop"].includes(client.value)) modes.push(el("option", {value: "unavailable"}, "Личная подписка · прямой чат"));
    if (["codex", "claude"].includes(client.value)) modes.push(el("option", {value: "subscription"}, "Моя подписка"));
    if (client.value !== "chatgpt_chat") modes.push(el("option", {value: "api_key"}, "Ключ API"));
    authMode.replaceChildren(...modes);
    accessChanged();
    modelChoices();
  };
  client.addEventListener("change", change); provider.addEventListener("change", modelChoices); authMode.addEventListener("change", accessChanged); change();
  const form = el("form", {class: "connection-form"}, el("label", {for: "client-choice"}, "Приложение"), client, installed, el("label", {for: "auth-choice"}, "Способ подключения"), authMode, accessHint, connectionFields);
  form.append(el("div", {class: "modal-footer"}, button("Отмена", closeModal), draftsLink, submit));
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (authMode.value === "unavailable") return;
    submit.disabled = true;
    try {
      const c = await api("/api/connections", "POST", {client: client.value, provider: provider.value, name: name.value.trim(), model: model.value.trim(), profile: profile.value, auth_mode: authMode.value});
      closeModal();
      snapshot.onboarding_complete = true;
      await refresh(); await page("connections");
      if (c.client === "api") await credentials(c);
      else if (c.client === "claude_desktop") desktopModal(c);
      else await installModal(c);
    } catch (error) { notify(error.message, true); } finally { submit.disabled = false; }
  });
  modal("Новое подключение", form);
}

async function installModal(c) {
  const plan = await api("/api/connections/" + c.id + "/plan");
  modal("Подключить " + clientName(c.client).split(" · ")[0],
    el("p", {}, "Сохраним копию прежних настроек. При отключении их можно восстановить."),
    el("details", {class: "connection-options"}, el("summary", {}, "Какой файл изменится?"), el("div", {class: "code-field"}, plan.path)),
    el("p", {class: "inline-note"}, "Затем перезапустите приложение и начните новую беседу."),
    el("div", {class: "modal-footer"}, button("Позже", closeModal), button("Применить настройки", async () => {
      await api("/api/connections/" + c.id + "/install", "POST");
      closeModal();
      await refresh();
      if (c.auth_mode === "subscription") await accountModal(c);
      else notify("Настройки применены. Перезапустите приложение.");
    }, "button primary")));
}

function renderAccountLogin(identity, state) {
  const connection = snapshot?.connections.find(item => item.id === identity);
  if (connection) connection.login_state = state;
  const status = $("account-login-status");
  if (!status || status.dataset.connection !== identity || status.dataset.state === state) return;
  const previous = status.dataset.state;
  status.dataset.state = state;
  $("account-login-start").classList.toggle("hidden", state === "pending");
  $("account-login-cancel").classList.toggle("hidden", state !== "pending");
  const messages = {
    pending: "Завершите вход в окне браузера. Результат появится здесь.",
    completed: "Вход завершён.",
    failed: "Клиент не завершил вход. Попробуйте войти ещё раз.",
    expired: "Время ожидания истекло. Нажмите кнопку входа, чтобы начать заново.",
  };
  if (messages[state]) status.textContent = messages[state];
  else if (previous === "pending") status.textContent = "Попытка входа отменена.";
}

async function accountModal(c) {
  await Promise.all([loadInventory(), refresh()]);
  const client = c.provider === "openai" ? "Codex" : "Claude Code";
  const hasDesktop = ["codex", "codex_desktop"].includes(c.client) && inventory.codex_desktop?.installed;
  const status = el("p", {class: "inline-note", id: "account-login-status", role: "status", "data-connection": c.id}, "Если вы уже вошли в " + client + ", повторять вход не нужно.");
  const path = "/api/connections/" + c.id;
  const start = button("Войти в " + client, async () => {
    const result = await api(path + "/login", "POST");
    renderAccountLogin(c.id, result.state);
  });
  const cancel = button("Отменить вход", async () => {
    const result = await api(path + "/login", "DELETE");
    renderAccountLogin(c.id, result.state);
  });
  start.id = "account-login-start";
  cancel.id = "account-login-cancel";
  modal("Подписка · " + client, status,
    el("div", {class: "actions"}, button("Проверить вход", async () => { const result = await api("/api/connections/" + c.id + "/account"); status.textContent = result.native_login ? "Вход найден на этом Mac. Срок подписки не проверялся." : "Вход не найден. Войдите в " + client + " через браузер."; }),
      start, cancel),
    el("p", {class: "hint"}, hasDesktop ? "Закройте Codex через ⌘Q, затем откройте проект заново." : "После входа перезапустите приложение и начните новую беседу."),
    el("div", {class: "modal-footer"}, button("Готово", closeModal, hasDesktop ? "button" : "button primary"), hasDesktop ? codexProjectButton(c) : null));
  renderAccountLogin(c.id, snapshot.connections.find(item => item.id === c.id)?.login_state || "idle");
}

async function credentials(c) {
  const data = await api("/api/connections/" + c.id + "/credentials");
  const key = el("input", {id: "local-api-key", type: "password", readonly: "", value: data.api_key});
  modal("Доступ к локальному API", el("p", {}, "Укажите эти параметры в своём приложении. Для отдельной беседы передавайте стабильный заголовок X-Privacy-Session."), el("label", {}, "Base URL"), el("div", {class: "code-field"}, data.base_url), el("label", {for: "local-api-key"}, "Локальный API-ключ"), key, el("div", {class: "modal-footer"}, button("Скопировать ключ", async () => { await navigator.clipboard.writeText(data.api_key); notify("Локальный ключ скопирован."); }), button("Готово", closeModal, "button primary")));
}

function desktopModal(c) {
  modal("Claude Desktop", el("p", {}, "После импорта Third-Party Inference запросы модели из Chat, Code и Cowork идут через ваш шлюз. Вы вводите сообщения прямо в Claude Desktop. Расходы учитываются в API-аккаунте."), el("ol", {}, el("li", {}, "Сохраните файл настройки кнопкой ниже."), el("li", {}, "В меню Help выберите Troubleshooting → Enable Developer Mode."), el("li", {}, "Developer → Configure Third-Party Inference. В списке конфигураций выберите Import configuration…"), el("li", {}, "Выберите Local-Privacy.json, затем Apply Changes → Relaunch now.")), el("p", {class: "hint"}, "При политике организации локальный импорт может быть недоступен. Настройки подписки не переносятся в API-режим."), el("div", {class: "actions"}, button("Сохранить файл настройки", async () => { const result = await api("/api/connections/" + c.id + "/desktop-export", "POST"); notify("Файл сохранён: " + result.path); }, "button primary"), modelButton("Открыть Claude", () => api("/api/connections/" + c.id + "/launch", "POST"))));
}

function validStatus(data) {
  return ["loading", "ready", "unavailable"].includes(data?.model_state)
    && typeof data.active_model_id === "string"
    && typeof data.onboarding_complete === "boolean" && typeof data.startup_error === "boolean"
    && Array.isArray(data.connections) && data.connections.every(c => c?.id && Object.hasOwn(providers, c.provider))
    && Array.isArray(data.recent) && data.recent.every(entry => entry && typeof entry === "object")
    && Object.keys(providers).every(id => Array.isArray(data.providers?.[id]?.models));
}

async function refresh() {
  const request = ++statusRequest;
  const previous = snapshot;
  clearTimeout(statusTimer);
  try {
    const data = await api("/api/status");
    if (request !== statusRequest) return;
    if (!validStatus(data)) throw new Error("Некорректный ответ Local Privacy.");
    const started = serviceState === "loading" && data.model_state !== "loading";
    snapshot = data;
    renderService(data.maintenance ? "maintenance" : data.model_state);
    render();
    renderRouteCheck(data.connections);
    document.querySelector(".sidebar").inert = false;
    $("loading").classList.add("hidden");
    $("content").classList.remove("hidden"); $("locked").classList.add("hidden");
    if (!previous || started || (catalog && data.active_model_id !== catalog.active_id)) loadCatalog();
    if (!previous && data.connections.length) loadInventory().then(render);
    const account = data.connections.find(c => c.id === $("account-login-status")?.dataset.connection);
    if (account) renderAccountLogin(account.id, account.login_state || "idle");
  }
  catch (error) {
    if (request !== statusRequest) return;
    snapshot = previous;
    renderService("offline");
    $("loading").classList.toggle("hidden", !!snapshot || error.code === "unauthorized");
    if (!snapshot && error.code !== "unauthorized") {
      $("loading").replaceChildren(el("h1", {}, "Нет связи с Local Privacy"),
        el("p", {}, "Проверьте, что приложение запущено на этом Mac."), button("Повторить", refresh));
    }
  }
  finally {
    if (request === statusRequest) {
      statusTimer = setTimeout(() => {
        if (!document.hidden || $("account-login-status")?.dataset.state === "pending") refresh();
      }, serviceState === "loading" ? 1200 : 5000);
    }
  }
}

document.querySelectorAll("[data-page]").forEach(x => x.addEventListener("click", () => page(x.dataset.page).catch(error => notify(error.message, true))));
$("close-modal").addEventListener("click", closeModal);
$("modal").addEventListener("cancel", () => $("modal-body").replaceChildren());
$("open-providers").addEventListener("click", async () => {
  await page("connections");
  $("provider-settings").open = true;
  $("providers-title").focus();
});
$("first-connection").addEventListener("click", connectionModal);
$("skip-onboarding").addEventListener("click", async () => {
  $("skip-onboarding").disabled = $("first-connection").disabled = true;
  try {
    await api("/api/onboarding", "PUT", {});
    snapshot.onboarding_complete = true;
    render();
    if (currentPage === "overview") $("add-connection").focus({preventScroll: true});
    refresh();
  } catch {
    notify("Не удалось сохранить выбор. Повторите попытку.", true);
  } finally {
    $("skip-onboarding").disabled = $("first-connection").disabled = false;
  }
});
$("retry-startup").addEventListener("click", async event => {
  const control = event.currentTarget;
  control.disabled = true;
  try {
    if (serviceState === "unavailable" && snapshot.startup_error) {
      await api("/api/models/retry", "POST", {});
      renderService("loading");
    }
  } catch (error) {
    notify(errors[error.code] || "Не удалось перезапустить модель. Повторите попытку.", true);
  } finally {
    await refresh();
    control.disabled = false;
  }
});
$("compare-models").addEventListener("click", event => {
  const button = event.currentTarget;
  const expand = button.getAttribute("aria-expanded") !== "true";
  button.setAttribute("aria-expanded", String(expand));
  renderCatalog();
  if (expand && $("catalog").getBoundingClientRect().top < 0) $("catalog").scrollIntoView({block: "start"});
});
$("reload-models").addEventListener("click", () => loadCatalog(true));
$("add-connection").addEventListener("click", connectionModal);
$("new-connection").addEventListener("click", connectionModal);
$("save-personal").addEventListener("click", async event => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    const categories = Array.from(document.querySelectorAll("#personal-categories input:checked"), field => field.value);
    const saved = await api("/api/privacy/personal", "PUT", {categories, nearby_area: $("nearby-area").value.trim(), ask_address: $("ask-address").checked});
    $("nearby-area").value = saved.nearby_area;
    notify("Правила применены к новым запросам и черновикам.");
  } catch (error) { notify(error.message, true); } finally { button.disabled = false; }
});
$("save-privacy").addEventListener("click", async event => {
  event.target.disabled = true;
  try { await api("/api/privacy", "PUT", {private_literals: $("private-literals").value.split("\n").map(x => x.trim()).filter(Boolean)}); notify("Словарь сохранён."); await refresh(); }
  catch (error) { notify(error.message, true); } finally { event.target.disabled = serviceState !== "ready"; }
});
$("clear-sessions").addEventListener("click", () => modal("Удалить данные сессий?", el("p", {}, "Все таблицы подстановок будут удалены. Подключения и API-ключи сохранятся. Продолжайте работу в новых беседах."), el("div", {class: "modal-footer"}, button("Отмена", closeModal), button("Удалить", async () => { await api("/api/privacy/sessions", "DELETE"); resetDrafts(); closeModal(); notify("Таблицы подстановок удалены."); }, "button danger"))));
$("detector-mode").addEventListener("change", () => {
  $("mmbert-options").classList.toggle("hidden", $("detector-mode").value !== "hybrid");
});
$("apply-detector").addEventListener("click", async () => {
  const path = $("detector-mode").value === "hybrid" ? $("mmbert-path").value.trim() : null;
  if (path === "") { notify(errors.invalid_model_path, true); $("mmbert-path").focus(); return; }
  if (serviceState === "ready" && path === snapshot.mmbert_path && (!snapshot.active_model_id || snapshot.active_model_id === "gliner")) { notify("Этот режим уже активен."); return; }
  const controls = [$("apply-detector"), $("replace-model"), $("detector-mode"), $("mmbert-path")];
  controls.forEach(control => control.disabled = true);
  $("apply-detector").textContent = "Проверяем файлы…";
  try {
    await api("/api/model", "PUT", {mmbert_path: path});
    await refresh();
    await loadCatalog();
    notify("Режим применён.");
  } catch (error) { notify(error.message, true); }
  finally {
    controls.forEach(control => control.disabled = false);
    $("apply-detector").textContent = "Применить режим";
  }
});
$("replace-model").addEventListener("click", async event => {
  event.target.disabled = true;
  try { notify("Проверяем и загружаем модель…"); await api("/api/model", "PUT", {path: $("model-path").value, threshold: Number($("model-threshold").value)}); await refresh(); await loadCatalog(); notify("Модель заменена."); }
  catch (error) { notify(error.message, true); } finally { event.target.disabled = false; }
});
refresh();
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    refresh();
    if (snapshot) loadCatalog();
  }
});

$("toggle-autostart").addEventListener("click", async event => {
  event.target.disabled = true;
  try { await api("/api/service", "PUT", {autostart: event.target.dataset.enabled !== "true"}); await loadService(); notify("Настройка применяется при следующем входе в систему."); }
  catch (error) { notify(error.message, true); } finally { event.target.disabled = false; }
});
document.documentElement.dataset.panel = "ready";
