const $ = id => document.getElementById(id);
const titles = {overview: "Обзор", connections: "Подключения", drafts: "Черновики Claude", privacy: "Приватность", quality: "Модель и качество"};
const names = {codex: "Codex Desktop и CLI", chatgpt_chat: "ChatGPT Desktop · обычный Chat", claude: "Claude Code · CLI", claude_desktop: "Claude Desktop · Chat, Code и Cowork", opencode: "OpenCode", api: "Своё приложение / API"};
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
  queue_full: "Шлюз занят. Повторите через несколько секунд.",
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
let refreshing = false;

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

function button(label, action, className = "button") {
  return el("button", {class: className, type: "button", onclick: async event => {
    const target = event.currentTarget;
    target.disabled = true;
    try { await action(); } catch (error) { notify(error.message, true); }
    finally { target.disabled = false; }
  }}, label);
}

function notify(message, error = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").className = "toast" + (error ? " error" : "");
  toastTimer = setTimeout(() => $("toast").classList.add("hidden"), error ? 10000 : 5000);
}

async function api(path, method = "GET", body) {
  const response = await fetch(path, {method, headers: {"x-gateway-token": token, ...(body === undefined ? {} : {"content-type": "application/json"})}, body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store"});
  const data = await response.json();
  if (!response.ok) {
    const code = data.error?.code || "request_failed";
    if (response.status === 401) {
      $("locked").classList.remove("hidden");
      $("content").classList.add("hidden");
    }
    throw Object.assign(new Error(errors[code] || "Не удалось выполнить действие: " + code), {code});
  }
  return data;
}

function modal(title, ...children) {
  $("modal-title").textContent = title;
  $("modal-body").replaceChildren(...children);
  if (!$("modal").open) $("modal").showModal();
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
  document.querySelectorAll(".page").forEach(x => x.classList.toggle("hidden", x.id !== "page-" + name));
  document.querySelectorAll(".nav").forEach(x => x.classList.toggle("active", x.dataset.page === name));
  $("breadcrumb").textContent = titles[name];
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
    const service = await api("/api/service");
    $("background-card").classList.toggle("hidden", !service.installed);
    $("toggle-autostart").disabled = !service.installed;
    $("toggle-autostart").dataset.enabled = String(service.autostart);
    $("toggle-autostart").textContent = service.autostart ? "Отключить автозапуск" : "Включить автозапуск";
  }
}

function empty(title, description) {
  return el("div", {class: "empty-state"}, el("div", {class: "empty-symbol"}, "◈"), el("strong", {}, title), el("p", {}, description));
}

function render() {
  const data = snapshot;
  $("address-notice").classList.toggle("hidden", !data.address_requests);
  $("connection-count").textContent = data.connections.length;
  $("service-dot").className = "status-dot ready";
  $("service-caption").textContent = data.maintenance ? "Обновление модели" : "Сервис работает";
  const ready = data.connections.some(c => (c.auth_mode === "subscription" || data.providers[c.provider].configured) && (c.installation === "installed" || c.last_reply));
  $("overall-state").textContent = ready ? "Подключения настроены" : "Осталось подключить";
  $("overall-state").className = "pill" + (ready ? "" : " warn");
  $("active-requests").textContent = data.inflight ? "В обработке: " + data.inflight : "";
  $("provider-summary").replaceChildren(...Object.entries(providers).map(([id, name]) => el("span", {class: "provider-chip" + (data.providers[id].configured ? " connected" : "")}, el("i"), name)));
  $("providers-list").replaceChildren(...Object.entries(providers).map(([id, name]) => el("article", {class: "card provider-card"}, el("span", {class: "provider-monogram"}, name[0]), el("div", {}, el("h3", {}, name), el("p", {}, data.providers[id].verified_at ? "Ключ проверен" : data.providers[id].configured ? "Ключ сохранён · не проверен" : "API-ключ не добавлен")), button(data.providers[id].configured ? "Управлять" : "Добавить ключ", () => providerModal(id)))));
  const activity = [...data.recent].reverse().map(x => {
    const results = {completed: "Подстановок: " + x.replacements, route_check: "Проверка из чата прошла", route_check_count: "Подсчёт для проверки из чата"};
    const label = results[x.result];
    return el("div", {class: "activity-row"}, el("strong", {}, providers[x.provider]),
      el("span", {class: "activity-result" + (label ? "" : " failed")}, label || "Остановлен · " + x.result),
      el("code", {}, x.request_id), el("span", {class: "muted"}, x.elapsed_ms + " мс"));
  });
  $("activity").replaceChildren(...(activity.length ? activity : [empty("Пока нет запросов", "Активность появится после первого обращения из подключённого инструмента.")]));
  $("connections-list").replaceChildren(...(data.connections.length ? data.connections.map(connectionCard) : [el("div", {class: "card wide-empty"}, empty("Подключите первый инструмент", "Используйте подписку в Codex или Claude Code либо добавьте API-ключ."), button("Подключить инструмент", connectionModal, "button primary"))]));
  $("model-name").textContent = data.mmbert_path ? "GLiNER + mmBERT-small · эксперимент" : data.detector === "gliner" ? "GLiNER · Multilingual PII" : "Правила без модели";
  $("model-details").textContent = (data.device || "cpu").toUpperCase() + (data.model ? " · Порог GLiNER " + data.threshold : "") + " · Обработка локально";
  $("model-status").textContent = data.model_state === "ready" ? "Загружена" : "Требует внимания";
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

function clientName(client) {
  return client === "codex_desktop" ? "Codex · локальный Desktop" : names[client] || client;
}

function codexProjectButton(c) {
  return button("Открыть проект в Codex", async () => {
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
  modal("Проверить маршрут из чата", el("p", {}, "Откройте пустой чат в подключённом клиенте и отправьте строку целиком. В ней только вымышленный адрес и одноразовый код. Если клиент обращается к провайдеру напрямую, он получит эту тестовую строку."),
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
    progress.textContent = "Шлюз получил это сообщение, скрыл тестовый адрес и вернул локальный ответ.";
  } else if (Date.now() >= Number(progress.dataset.expires)) {
    progress.textContent = "Время вышло. Маршрут этого чата не подтверждён. Проверьте настройки подключения и повторите проверку.";
  }
}

function connectionCard(c) {
  const installed = c.installation === "installed";
  const state = c.installation === "configuration_changed" ? "Настройки изменены" : c.last_reply ? "Получен ответ через шлюз" : installed ? "Настройки применены" : c.last_seen ? "Локальный доступ проверен" : "Готово к настройке";
  const actions = [];
  if (c.client === "api") actions.push(button("Параметры API", () => credentials(c)));
  else if (c.client === "claude_desktop") actions.push(button("Настроить Desktop", () => desktopModal(c)));
  else if (!installed && c.installation !== "configuration_changed") actions.push(button("Подключить", () => installModal(c), "button primary"));
  if (installed && ["codex", "codex_desktop"].includes(c.client) && inventory.codex_desktop?.installed) actions.push(codexProjectButton(c));
  if (installed && c.client !== "codex_desktop" && (c.client !== "codex" || inventory.codex?.installed)) actions.push(button(c.client === "codex" ? "Открыть CLI" : "Открыть", async () => { await api("/api/connections/" + c.id + "/launch", "POST"); notify("Клиент открыт. Начните новую беседу."); }));
  if (installed && c.auth_mode === "subscription") actions.push(button("Аккаунт и вход", () => accountModal(c)));
  if (["codex", "codex_desktop", "claude", "claude_desktop"].includes(c.client)) actions.push(button("Проверить в чате", () => checkInChat(c)));
  actions.push(button("Проверить связь", async () => { await api("/api/connections/" + c.id + "/check", "POST"); notify("Локальный доступ работает. Облачные запросы не отправлялись."); await refresh(); }));
  if (c.installation !== "not_installed") actions.push(button("Отключить", async () => { await api("/api/connections/" + c.id + "/uninstall", "POST"); notify("Исходные настройки восстановлены."); await refresh(); }, "button secondary"));
  actions.push(button("Удалить", async () => { modal("Удалить подключение?", el("p", {}, "Локальный ключ будет отозван, таблицы подстановок этого подключения удалены."), el("div", {class: "modal-footer"}, button("Отмена", closeModal), button("Удалить", async () => { await api("/api/connections/" + c.id, "DELETE"); closeModal(); await refresh(); }, "button danger"))); }, "text-button"));
  const received = c.route_check?.received_at;
  const receipt = received ? el("p", {class: "hint"}, "Проверка из чата прошла " + new Date(received * 1000).toLocaleString("ru-RU")) : null;
  return el("article", {class: "card connection-card"}, el("div", {class: "card-top"}, el("div", {}, el("h3", {}, c.name), el("span", {class: "provider-name"}, clientName(c.client))), el("span", {class: "pill"}, state)), el("div", {class: "connection-meta"}, (c.auth_mode === "subscription" ? "Подписка · " : "API · ") + providers[c.provider] + " · " + (c.model === "auto" ? "Модель выбирается в клиенте" : c.model), el("br"), c.profile === "contacts" ? "Обычный профиль" : "Расширенный профиль"), receipt, el("div", {class: "actions"}, actions));
}

function providerModal(provider) {
  const status = snapshot.providers[provider];
  const input = el("input", {id: "provider-key", type: "password", autocomplete: "off", spellcheck: "false", placeholder: "Вставьте API-ключ"});
  const form = el("form", {}, el("p", {}, "Ключ хранится зашифрованно на этом устройстве. Сохранение ключа не отправляет запросы провайдеру."), el("label", {for: "provider-key"}, "API-ключ " + providers[provider]), input);
  const save = el("button", {type: "submit", class: "button primary"}, status.configured ? "Заменить ключ" : "Сохранить ключ");
  form.append(el("div", {class: "modal-footer"}, save));
  form.addEventListener("submit", async event => {
    event.preventDefault(); save.disabled = true;
    try { await api("/api/providers/" + provider, "PUT", {key: input.value.trim()}); input.value = ""; closeModal(); await refresh(); notify("Ключ сохранён. Облачная проверка не выполнялась."); }
    catch (error) { notify(error.message, true); } finally { save.disabled = false; }
  });
  if (status.configured) form.append(el("div", {class: "actions"}, button("Проверить ключ и получить модели", async () => { await api("/api/providers/" + provider + "/check", "POST"); await refresh(); closeModal(); notify("Ключ проверен через каталог моделей. Генерация не выполнялась."); }), button("Удалить ключ", async () => { await api("/api/providers/" + provider, "DELETE"); closeModal(); await refresh(); }, "text-button")), el("p", {class: "hint"}, "Проверка обращается к облачному каталогу моделей; тексты не отправляются."));
  modal(providers[provider], form);
}

async function loadInventory() {
  if (inventory.codex_desktop) return;
  inventoryRequest ??= api("/api/integrations").then(data => { inventory = data; }).catch(() => { inventoryRequest = null; });
  await inventoryRequest;
}

async function connectionModal() {
  if (!snapshot) { notify("Подождите подключения к локальному сервису."); return; }
  await loadInventory();
  const client = el("select", {id: "client-choice"}, ...Object.entries(names).map(([id, name]) => el("option", {value: id}, name)));
  client.value = "codex";
  const provider = el("select", {id: "provider-choice"}, ...Object.entries(providers).map(([id, name]) => el("option", {value: id}, name)));
  const name = el("input", {id: "connection-name", value: "Мой Codex", maxlength: "80", required: ""});
  const model = el("input", {id: "connection-model", list: "model-options", required: "", placeholder: "Идентификатор модели"});
  const options = el("datalist", {id: "model-options"});
  const profile = el("select", {id: "profile-choice"}, el("option", {value: "contacts"}, "Обычный · контакты, имена, секреты"), el("option", {value: "project"}, "Расширенный · также организации и пути"));
  const installed = el("p", {class: "hint"});
  const authMode = el("select", {id: "auth-choice"});
  const accessHint = el("p", {class: "inline-note", id: "access-hint", "aria-live": "polite"});
  const modelLabel = el("label", {for: "connection-model"});
  const modelHint = el("p", {class: "hint"});
  const connectionFields = el("div", {}, el("label", {for: "connection-name"}, "Название"), name, el("label", {for: "provider-choice"}, "Провайдер"), provider, modelLabel, model, options, modelHint, el("label", {for: "profile-choice"}, "Защита данных"), profile);
  const submit = el("button", {class: "button primary", type: "submit"}, "Создать подключение");
  const accessChanged = () => {
    const unavailable = authMode.value === "unavailable";
    connectionFields.hidden = unavailable;
    name.required = !unavailable;
    submit.disabled = unavailable;
    submit.textContent = unavailable ? "Подключение недоступно" : "Создать подключение";
    const subscription = authMode.value === "subscription";
    model.required = !subscription && !unavailable;
    model.placeholder = subscription ? "Автоматически · выбор в клиенте" : "Идентификатор модели";
    modelLabel.textContent = subscription ? "Модель (необязательно)" : "Модель в вашем API-аккаунте";
    modelHint.textContent = subscription ? "Оставьте пустым, чтобы использовать выбор модели в Codex или Claude Code." : "Введите ID модели. После проверки API-ключа появится список доступных моделей.";
    if (client.value === "chatgpt_chat") accessHint.textContent = "В обычном Chat можно обработать текст вручную. Выделите его в поле ввода и выберите в меню приложения «Службы → Скрыть данные в выделении». Файлы и дальнейшая переписка отправляются напрямую.";
    else if (unavailable) accessHint.textContent = "При личном входе выделите текст в Claude и выберите в меню приложения «Службы → Скрыть данные в выделении». Для автоматической обработки модельных запросов выберите API-ключ и импортируйте настройки Third-Party Inference.";
    else if (client.value === "claude_desktop") accessHint.textContent = "После импорта Third-Party Inference вводите сообщения в штатном окне Claude. Запросы к модели идут через Local Privacy с оплатой по API.";
    else if (client.value === "codex") accessHint.textContent = "Пишите в окне проекта Codex на этом Mac или в терминале. Перед отправкой модели Local Privacy маскирует распознанные данные. Обычный ChatGPT и задачи Codex Cloud работают отдельно. " + (subscription ? "Используется ваш вход в ChatGPT." : "Запросы оплачиваются по API.");
    else if (subscription) accessHint.textContent = "Войдите в Claude Code CLI по своей подписке. Настройки терминала действуют для запросов модели из CLI.";
    else accessHint.textContent = "Добавьте API-ключ провайдера в Local Privacy. Запросы оплачиваются по условиям API.";
  };
  const modelChoices = () => { options.replaceChildren(...snapshot.providers[provider.value].models.map(x => el("option", {value: x}))); model.value = ""; };
  const change = () => {
    const fixed = ["codex", "chatgpt_chat"].includes(client.value) ? "openai" : client.value.startsWith("claude") ? "anthropic" : null;
    provider.disabled = !!fixed;
    if (fixed) provider.value = fixed;
    name.value = "Мой " + (names[client.value].split(" · ")[0]);
    const item = client.value === "codex" && inventory.codex_desktop?.installed ? inventory.codex_desktop : inventory[client.value];
    installed.textContent = client.value === "chatgpt_chat" ? "" : client.value === "api" ? "Доступ для вашего SDK или приложения." : item?.installed ? "Клиент найден" + (item.version ? " · " + item.version : "") : "Клиент не найден. Настройки можно подготовить заранее.";
    const modes = [];
    if (["chatgpt_chat", "claude_desktop"].includes(client.value)) modes.push(el("option", {value: "unavailable"}, "Личная подписка · прямой чат"));
    if (["codex", "claude"].includes(client.value)) modes.push(el("option", {value: "subscription"}, "Моя подписка · без API-ключа"));
    if (client.value !== "chatgpt_chat") modes.push(el("option", {value: "api_key"}, "API-ключ провайдера"));
    authMode.replaceChildren(...modes);
    accessChanged();
    modelChoices();
  };
  client.addEventListener("change", change); provider.addEventListener("change", modelChoices); authMode.addEventListener("change", accessChanged); change();
  const form = el("form", {}, el("label", {for: "client-choice"}, "Инструмент"), client, installed, el("label", {for: "auth-choice"}, "Способ подключения"), authMode, accessHint, connectionFields);
  form.append(el("div", {class: "modal-footer"}, button("Отмена", closeModal), submit));
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (authMode.value === "unavailable") return;
    submit.disabled = true;
    try {
      const c = await api("/api/connections", "POST", {client: client.value, provider: provider.value, name: name.value.trim(), model: model.value.trim(), profile: profile.value, auth_mode: authMode.value});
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
  modal("Подключить " + clientName(c.client).split(" · ")[0], el("p", {}, "Local Privacy изменит настройки провайдера и сохранит зашифрованную копию исходного файла для отката."), el("div", {class: "code-field"}, plan.path), el("div", {class: "inline-note"}, c.auth_mode === "subscription" ? "Существующий вход остаётся в официальном клиенте. После применения полностью перезапустите клиент и начните новую беседу." : "После применения полностью перезапустите клиент и начните новую беседу. Ключ облачного провайдера в файл клиента не попадёт."), el("div", {class: "modal-footer"}, button("Позже", closeModal), button("Применить настройки", async () => { await api("/api/connections/" + c.id + "/install", "POST"); closeModal(); await refresh(); if (c.auth_mode === "subscription") accountModal(c); else notify("Настройки применены. Перезапустите клиент."); }, "button primary")));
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
    completed: "Официальный клиент завершил вход. Его можно проверить кнопкой «Проверить вход».",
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
  const status = el("p", {class: "inline-note", id: "account-login-status", role: "status", "data-connection": c.id}, "Если вы уже вошли в " + client + " по подписке, повторный вход не нужен.");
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
  modal("Подписка · " + client, el("p", {}, "Вход и обновление доступа выполняет официальный клиент. Пароль и токены не нужно копировать в Local Privacy."), status,
    el("div", {class: "actions"}, button("Проверить вход", async () => { const result = await api("/api/connections/" + c.id + "/account"); status.textContent = result.native_login ? "В клиенте сохранён подписочный вход. Срок действия и доступность тарифа без облачного запроса не проверялись." : "Подписочный вход не найден. Нажмите «Войти в " + client + "» и завершите вход в браузере."; }),
      start, cancel),
    el("p", {class: "hint"}, hasDesktop ? "Если Codex открыт, завершите его через ⌘Q. Нажмите «Открыть проект в Codex» и выберите папку. Откроется новый чат в том же приложении." : "Проверка входа читает только локальное состояние клиента. После входа откройте клиент заново и начните новую беседу."),
    el("div", {class: "modal-footer"}, button("Готово", closeModal, hasDesktop ? "button" : "button primary"), hasDesktop ? codexProjectButton(c) : null));
  renderAccountLogin(c.id, snapshot.connections.find(item => item.id === c.id)?.login_state || "idle");
}

async function credentials(c) {
  const data = await api("/api/connections/" + c.id + "/credentials");
  const key = el("input", {id: "local-api-key", type: "password", readonly: "", value: data.api_key});
  modal("Доступ к локальному API", el("p", {}, "Укажите эти параметры в своём приложении. Для отдельной беседы передавайте стабильный заголовок X-Privacy-Session."), el("label", {}, "Base URL"), el("div", {class: "code-field"}, data.base_url), el("label", {for: "local-api-key"}, "Локальный API-ключ"), key, el("div", {class: "modal-footer"}, button("Скопировать ключ", async () => { await navigator.clipboard.writeText(data.api_key); notify("Локальный ключ скопирован."); }), button("Готово", closeModal, "button primary")));
}

function desktopModal(c) {
  modal("Claude Desktop", el("p", {}, "После импорта Third-Party Inference запросы модели из Chat, Code и Cowork идут через ваш шлюз. Вы вводите сообщения прямо в Claude Desktop. Расходы учитываются в API-аккаунте."), el("ol", {}, el("li", {}, "Сохраните файл настройки кнопкой ниже."), el("li", {}, "В меню Help выберите Troubleshooting → Enable Developer Mode."), el("li", {}, "Developer → Configure Third-Party Inference. В списке конфигураций выберите Import configuration…"), el("li", {}, "Выберите Local-Privacy.json, затем Apply Changes → Relaunch now.")), el("p", {class: "hint"}, "При политике организации локальный импорт может быть недоступен. Настройки подписки не переносятся в API-режим."), el("div", {class: "actions"}, button("Сохранить файл настройки", async () => { const result = await api("/api/connections/" + c.id + "/desktop-export", "POST"); notify("Файл сохранён: " + result.path); }, "button primary"), button("Открыть Claude", () => api("/api/connections/" + c.id + "/launch", "POST"))));
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    snapshot = await api("/api/status");
    $("content").classList.remove("hidden"); $("locked").classList.add("hidden");
    render(); renderRouteCheck(snapshot.connections);
    const account = snapshot.connections.find(c => c.id === $("account-login-status")?.dataset.connection);
    if (account) renderAccountLogin(account.id, account.login_state || "idle");
  }
  catch (error) { $("service-dot").className = "status-dot error"; $("service-caption").textContent = "Нет связи с сервисом"; if (!snapshot) notify(error.message, true); }
  finally { refreshing = false; }
}

async function benchmark() {
  try {
    const result = await api("/api/benchmark");
    if (!result.available) return;
    const report = result.report;
    const percent = value => (100 * value).toLocaleString("ru-RU", {maximumFractionDigits: 2}) + "%";
    const metrics = [
      [percent(report.entity_coverage), "Полностью скрытые сущности"],
      [percent(report.f1), "Точные границы и категория · F1"],
      [report.latency_p95_ms.toFixed(0) + " мс", "Задержка · p95"],
    ];
    const details = Object.entries(report.by_language || {}).map(([lang, scores]) => {
      const name = {en: "Английский", ru: "Русский"}[lang] || lang;
      return el("p", {}, name + " · полное покрытие " + percent(scores.entity_coverage) +
        ", скрыто символов вне разметки " + percent(scores.extra_masked_character_rate) + ".");
    });
    $("benchmark-panel").replaceChildren(
      el("h2", {}, "Офлайн-бенчмарк · " + report.examples + " текстов"),
      el("p", {}, "Сохранённый отчёт для указанной ниже модели. Переключение режима не пересчитывает эти показатели."),
      el("p", {}, report.date + " · " + report.model_name + " · Профиль «" + (report.profile === "contacts" ? "Контакты" : "Проект") + "»"),
      el("div", {class: "metric-grid"}, ...metrics.map(([value, label]) =>
        el("div", {}, el("span", {class: "metric-value"}, value), el("span", {class: "metric-label"}, label)))),
      ...details,
      el("p", {}, "Измерение на синтетических текстах. Для русского источника размечены имена и адреса. Доля скрытых символов вне разметки считается от всего неразмеченного текста."),
      el("p", {class: "hint"}, "Набор " + report.suite_id)
    );
  } catch (_) {}
}

document.querySelectorAll(".nav").forEach(x => x.addEventListener("click", () => page(x.dataset.page).catch(error => notify(error.message, true))));
$("close-modal").addEventListener("click", closeModal);
$("modal").addEventListener("cancel", () => $("modal-body").replaceChildren());
$("open-providers").addEventListener("click", () => page("connections"));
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
  catch (error) { notify(error.message, true); } finally { event.target.disabled = false; }
});
$("clear-sessions").addEventListener("click", () => modal("Удалить данные сессий?", el("p", {}, "Все таблицы подстановок будут удалены. Подключения и API-ключи сохранятся. Продолжайте работу в новых беседах."), el("div", {class: "modal-footer"}, button("Отмена", closeModal), button("Удалить", async () => { await api("/api/privacy/sessions", "DELETE"); resetDrafts(); closeModal(); notify("Таблицы подстановок удалены."); }, "button danger"))));
$("detector-mode").addEventListener("change", () => {
  $("mmbert-options").classList.toggle("hidden", $("detector-mode").value !== "hybrid");
});
$("apply-detector").addEventListener("click", async () => {
  const path = $("detector-mode").value === "hybrid" ? $("mmbert-path").value.trim() : null;
  if (path === "") { notify(errors.invalid_model_path, true); $("mmbert-path").focus(); return; }
  if (path === snapshot.mmbert_path) { notify("Этот режим уже активен."); return; }
  const controls = [$("apply-detector"), $("replace-model"), $("detector-mode"), $("mmbert-path")];
  controls.forEach(control => control.disabled = true);
  $("apply-detector").textContent = "Проверяем файлы…";
  try {
    await api("/api/model", "PUT", {mmbert_path: path});
    await refresh();
    notify("Режим применён.");
  } catch (error) { notify(error.message, true); }
  finally {
    controls.forEach(control => control.disabled = false);
    $("apply-detector").textContent = "Применить режим";
  }
});
$("replace-model").addEventListener("click", async event => {
  event.target.disabled = true;
  try { notify("Проверяем и загружаем модель…"); await api("/api/model", "PUT", {path: $("model-path").value, threshold: Number($("model-threshold").value)}); await refresh(); notify("Модель заменена."); }
  catch (error) { notify(error.message, true); } finally { event.target.disabled = false; }
});
refresh().then(async () => { if (snapshot) { await loadInventory(); render(); await benchmark(); } });
setInterval(() => {
  if (!document.hidden || $("account-login-status")?.dataset.state === "pending") refresh();
}, 5000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });

$("toggle-autostart").addEventListener("click", async event => {
  event.target.disabled = true;
  try { await api("/api/service", "PUT", {autostart: event.target.dataset.enabled !== "true"}); await page("privacy"); notify("Настройка применяется при следующем входе в систему."); }
  catch (error) { notify(error.message, true); } finally { event.target.disabled = false; }
});
