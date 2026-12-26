let currentDraft = null;
let draftBusy = false;
let draftHistory = [];
let draftsVisited = false;
let draftExpiryTimer;

function draftStatus(message = "", error = false) {
  $("draft-status").textContent = message;
  $("draft-status").classList.toggle("error", error);
}

function draftControls() {
  for (const id of ["draft-history", "draft-source", "draft-profile", "draft-delete", "draft-hide", "draft-reply", "draft-copy"]) {
    $(id).disabled = draftBusy;
  }
  $("draft-prepare").disabled = draftBusy || !$("draft-source").value.trim();
  $("draft-restore").disabled = draftBusy || !$("draft-reply").value.trim() || !currentDraft;
  $("draft-open").disabled = draftBusy || !currentDraft?.fits_link;
  $("draft-target").disabled = $("draft-open").disabled;
  $("draft-address").classList.toggle("hidden", !currentDraft?.may_share_address);
  $("draft-address").disabled = $("draft-open").disabled;
  $("page-drafts").setAttribute("aria-busy", String(draftBusy));
}

function draftTime(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString("ru-RU", {hour: "2-digit", minute: "2-digit", second: "2-digit"});
}

function renderDraftList() {
  const choice = $("draft-history");
  choice.replaceChildren(el("option", {value: ""}, "Новый черновик"));
  for (const draft of draftHistory) {
    choice.append(el("option", {value: draft.id}, "Черновик от " + draftTime(draft.created_at) + " · " + draft.id.slice(0, 4)));
  }
  choice.value = currentDraft?.id || "";
  $("draft-picker").classList.toggle("hidden", !draftHistory.length);
}

function clearDraftResult() {
  $("draft-result").classList.add("hidden");
  $("draft-restored").value = "";
  $("draft-restore-stats").textContent = "";
}

function selectDraft(draft) {
  clearTimeout(draftExpiryTimer);
  currentDraft = draft;
  $("draft-compose").classList.toggle("hidden", !!draft);
  $("draft-reviewed").classList.toggle("hidden", !draft);
  $("draft-reply").value = "";
  clearDraftResult();
  $("draft-masked").value = draft?.masked || "";
  $("draft-counts").textContent = draft ? "Заменено фрагментов — " + draft.replacements + ". Восстановление доступно до " + draftTime(draft.expires_at) + "." : "";
  if (draft) {
    $("draft-link-note").textContent = draft.fits_link
      ? "Проверьте черновик в Claude и нажмите «Отправить». Чтобы продолжить открытый диалог, скопируйте проверенный текст и вставьте его в беседу."
      : "Этот текст превышает лимит ссылки Claude. Нажмите «Скопировать текст для Claude» и вставьте его целиком в нужную беседу.";
    draftExpiryTimer = setTimeout(() => forgetExpired(draft.id), Math.max(0, draft.expires_at * 1000 - Date.now()));
  }
  renderDraftList();
  draftControls();
}

function forgetExpired(id) {
  draftHistory = draftHistory.filter(d => d.id !== id);
  if (currentDraft?.id === id) {
    selectDraft(null);
    draftStatus(errors.draft_expired, true);
  } else {
    renderDraftList();
  }
}

function resetDrafts() {
  draftHistory = [];
  $("draft-source").value = "";
  selectDraft(null);
  draftStatus();
}

async function withDraftAction(action) {
  if (draftBusy) return;
  draftBusy = true;
  draftControls();
  try {
    await action();
  } catch (error) {
    if (error.code === "draft_expired") {
      const missing = $("draft-history").value;
      if (missing) forgetExpired(missing);
    }
    if (error.code === "draft_changed" && currentDraft) {
      try { selectDraft(await api("/api/desktop-drafts/" + currentDraft.id)); } catch { selectDraft(null); }
    }
    renderDraftList();
    draftStatus(error.message, true);
    notify(error.message, true);
  } finally {
    draftBusy = false;
    draftControls();
  }
}

async function showDrafts() {
  await withDraftAction(async () => {
    const {drafts} = await api("/api/desktop-drafts");
    draftHistory = drafts;
    if (currentDraft && !drafts.some(d => d.id === currentDraft.id)) {
      forgetExpired(currentDraft.id);
    } else if (currentDraft && drafts.find(d => d.id === currentDraft.id)?.revision !== currentDraft.revision) {
      selectDraft(await api("/api/desktop-drafts/" + currentDraft.id));
      draftStatus(errors.draft_changed);
    } else if (!draftsVisited && drafts.length && !$("draft-source").value) {
      selectDraft(await api("/api/desktop-drafts/" + drafts[0].id));
    } else {
      renderDraftList();
    }
    draftsVisited = true;
  });
}

$("draft-source").addEventListener("input", draftControls);
$("draft-reply").addEventListener("input", () => {
  clearDraftResult();
  draftControls();
});
$("draft-history").addEventListener("change", () => {
  const id = $("draft-history").value;
  withDraftAction(async () => {
    const draft = id ? await api("/api/desktop-drafts/" + id) : null;
    selectDraft(draft);
    draftStatus();
    (draft ? $("draft-masked") : $("draft-source")).focus();
  });
});

$("draft-prepare").addEventListener("click", () => withDraftAction(async () => {
  draftStatus("Проверяем текст на этом устройстве…");
  const draft = await api("/api/desktop-drafts", "POST", {text: $("draft-source").value, profile: $("draft-profile").value});
  $("draft-source").value = "";
  draftHistory.unshift({id: draft.id, created_at: draft.created_at, revision: draft.revision});
  selectDraft(draft);
  draftStatus();
  $("draft-masked").focus();
}));

$("draft-open").addEventListener("click", () => withDraftAction(async () => {
  if (!currentDraft?.fits_link) return;
  const id = currentDraft.id;
  draftStatus("Открываем черновик в Claude Desktop…");
  await api("/api/desktop-drafts/" + id + "/open", "POST", {target: $("draft-target").value, revision: currentDraft.revision});
  if (currentDraft?.id === id) draftStatus("Черновик передан Claude Desktop. Отправку подтверждаете вы в окне Claude.");
}));

$("draft-address").addEventListener("click", () => withDraftAction(async () => {
  const draft = currentDraft;
  if (!draft?.may_share_address) return;
  const target = $("draft-target").value;
  const options = await api("/api/desktop-drafts/" + draft.id + "/address-options");
  if (draft.revision !== options.revision) throw Object.assign(new Error(errors.draft_changed), {code: "draft_changed"});
  addressModal("Открыть черновик с адресом?", {...options, masked: draft.masked, destination: "Claude Desktop · " + target + ". Проверьте текст перед открытием."},
    async choice => {
      await api("/api/desktop-drafts/" + draft.id + "/open", "POST", {target, revision: draft.revision, address_token: choice});
      draftStatus("В Claude передан черновик с разрешённым адресом. Отправку подтверждаете вы.");
    }, async () => {});
}));

$("draft-hide").addEventListener("click", () => withDraftAction(async () => {
  if (!currentDraft) return;
  const box = $("draft-masked");
  const start = Array.from(box.value.slice(0, box.selectionStart)).length;
  const end = Array.from(box.value.slice(0, box.selectionEnd)).length;
  const draft = await api("/api/desktop-drafts/" + currentDraft.id + "/hide", "POST", {revision: currentDraft.revision, start, end});
  const item = draftHistory.find(d => d.id === draft.id);
  if (item) item.revision = draft.revision;
  selectDraft(draft);
  draftStatus("Совпадения скрыты. Проверьте обновлённый текст.");
  box.focus();
}));

$("draft-copy").addEventListener("click", () => withDraftAction(async () => {
  if (!currentDraft) return;
  const reviewed = currentDraft;
  const checkedText = api("/api/desktop-drafts/" + reviewed.id).then(latest => {
    if (latest.revision !== reviewed.revision || currentDraft?.id !== reviewed.id) {
      throw Object.assign(new Error(errors.draft_changed), {code: "draft_changed"});
    }
    return reviewed.masked;
  });
  let copied = false;
  if (typeof ClipboardItem === "function" && navigator.clipboard?.write) {
    const blob = checkedText.then(text => new Blob([text], {type: "text/plain"}));
    blob.catch(() => {});
    try {
      await navigator.clipboard.write([new ClipboardItem({"text/plain": blob})]);
      copied = true;
    } catch {}
  }
  const text = await checkedText;
  if (!copied) {
    try { await navigator.clipboard.writeText(text); copied = true; } catch {}
  }
  if (copied) {
    draftStatus("Проверенный текст скопирован. Вставьте его в нужную беседу Claude.");
    notify("Текст для Claude скопирован.");
  } else {
    $("draft-masked").focus();
    $("draft-masked").select();
    draftStatus("Текст для Claude выделен. Скопируйте его обычным сочетанием клавиш.");
  }
}));

$("draft-restore").addEventListener("click", () => withDraftAction(async () => {
  const id = currentDraft?.id;
  if (!id) return;
  const result = await api("/api/desktop-drafts/" + id + "/restore", "POST", {text: $("draft-reply").value});
  if (currentDraft?.id !== id) return;
  $("draft-restored").value = result.text;
  const parts = ["Восстановлено фрагментов — " + result.restored + "."];
  if (result.protected) parts.push("Секреты остались скрытыми (" + result.protected + ").");
  if (result.unresolved) parts.push("Чужие или изменённые метки остались в тексте (" + result.unresolved + ").");
  $("draft-restore-stats").textContent = parts.join(" ");
  $("draft-result").classList.remove("hidden");
  draftStatus();
  $("draft-restored").focus();
}));

$("draft-delete").addEventListener("click", () => {
  const id = currentDraft?.id;
  if (!id) return;
  modal("Удалить черновик?", el("p", {}, "Таблица замен будет удалена с этого устройства. Восстановить ответ по этому черновику больше не получится."), el("div", {class: "modal-footer"},
    button("Отмена", closeModal), button("Удалить черновик", async () => {
      await api("/api/desktop-drafts/" + id, "DELETE");
      closeModal();
      draftHistory = draftHistory.filter(d => d.id !== id);
      if (currentDraft?.id === id) selectDraft(null);
      else renderDraftList();
      draftStatus("Черновик удалён.");
    }, "button danger")));
});
