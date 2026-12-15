(function () {
  "use strict";

  var STORAGE_KEY = "sparshBeautyClientId";
  var CHANNEL_NAME = "sparsh-beauty-session-claims";

  var messagesEl = document.getElementById("messages");
  var inputEl = document.getElementById("messageInput");
  var sendBtn = document.getElementById("sendButton");
  var statusEl = document.getElementById("status");
  var newBtn = document.getElementById("newConversation");
  var providerModeEl = document.getElementById("providerModeNotice");

  // Diagnostic-only provider details. Never rendered to the customer.
  var providerState = { label: "", message: "", status: "unknown", mode: "", lastError: null };

  var tabToken = crypto.randomUUID();
  var channel = "BroadcastChannel" in window ? new BroadcastChannel(CHANNEL_NAME) : null;
  var ws = null;
  var reconnectTimer = null;
  var clientId = getOrCreateClientId();

  // Deployment URLs come from static/config.js. Session overrides let one
  // static build target another backend during a demonstration test.
  var CONFIG = (function () {
    var value = Object.assign(
      { apiBaseUrl: "", wsBaseUrl: "" },
      window.SPARSH_BEAUTY_CONFIG || {}
    );
    try {
      var api = sessionStorage.getItem("timPotterApiBaseUrl");
      var wsBase = sessionStorage.getItem("timPotterWsBaseUrl");
      if (api !== null) value.apiBaseUrl = api;
      if (wsBase !== null) value.wsBaseUrl = wsBase;
    } catch (error) { /* ignore */ }
    return value;
  })();

  function apiUrl(path) {
    return String(CONFIG.apiBaseUrl || "").replace(/\/+$/, "") + path;
  }

  function getOrCreateClientId() {
    var id = null;
    try { id = sessionStorage.getItem(STORAGE_KEY); } catch (error) { id = null; }
    if (!id) {
      id = crypto.randomUUID();
      try { sessionStorage.setItem(STORAGE_KEY, id); } catch (error) { /* ignore */ }
    }
    return id;
  }

  function persistClientId(id) {
    clientId = id;
    try { sessionStorage.setItem(STORAGE_KEY, id); } catch (error) { /* ignore */ }
  }

  function buildWsUrl() {
    var base = CONFIG.wsBaseUrl;
    if (!base) {
      var protocol = location.protocol === "https:" ? "wss:" : "ws:";
      base = protocol + "//" + location.host;
    }
    return String(base).replace(/\/+$/, "") + "/ws/" + encodeURIComponent(clientId);
  }

  function setStatus(text) {
    if (statusEl) statusEl.textContent = text;
  }

  function recordProviderInfo(data) {
    if (!data) return;
    if (typeof data.provider_label === "string") providerState.label = data.provider_label;
    if (typeof data.provider_message === "string") providerState.message = data.provider_message;
    if (typeof data.provider_status === "string") providerState.status = data.provider_status;
    if (typeof data.provider_mode === "string") providerState.mode = data.provider_mode;
    renderProviderMode();
  }

  function renderProviderMode() {
    if (!providerModeEl) return;
    var isMock = providerState.mode === "mock" || providerState.status === "mock";
    if (isMock) {
      providerModeEl.hidden = false;
      providerModeEl.textContent =
        "Mock demo mode: no AI model is connected on this server, so replies are fixed examples. Add the provider API key to the server environment to enable the AI.";
    } else {
      providerModeEl.hidden = true;
      providerModeEl.textContent = "";
    }
  }

  function connectedStatus() {
    if (providerState.mode === "mock" || providerState.status === "mock") {
      return "Mock demo mode — AI not connected";
    }
    if (providerState.mode === "groq" || providerState.status === "groq_ready") {
      return "AI connected";
    }
    return "Assistant ready";
  }

  // Translate a provider error into plain language without concealing that
  // the response failed or substituting a generated answer.
  function clientSafeError(text) {
    var value = String(text || "").toLowerCase();
    if (value.indexOf("unverified claim") !== -1 || value.indexOf("verify") !== -1) {
      return "I can help with the trip details you've shared, but I can't confirm prices, availability, or bookings here. If you'd like, share your travel month, number of travellers, or budget and I'll help shape the enquiry.";
    }
    if (value.indexOf("authentication") !== -1 || value.indexOf("configuration") !== -1) {
      return "The assistant is temporarily unavailable. No answer was generated. Please try again shortly.";
    }
    if (value.indexOf("groq model") !== -1 || value.indexOf("groq_model") !== -1) {
      return "The assistant's AI model setting is not valid for this account. Please ask the administrator to update it. No answer was generated.";
    }
    if (value.indexOf("groq provider error") !== -1) {
      return "The assistant's AI provider rejected the request. No substitute answer was generated. Please check the provider settings or try again later.";
    }
    if (value.indexOf("rate limit") !== -1) {
      return "The assistant has reached its AI usage limit for now. No answer was generated. Please try again in a few minutes.";
    }
    if (value.indexOf("timed out") !== -1) {
      return "The assistant took too long to respond. No answer was generated. Please try again.";
    }
    if (value.indexOf("unavailable") !== -1 || value.indexOf("unexpected response") !== -1) {
      return "The assistant is temporarily unavailable. No answer was generated. Please try again shortly.";
    }
    return "The assistant couldn't complete this response. No substitute answer was generated. Please try again.";
  }

  function isFailed(data) {
    return Boolean(data && (data.error || data.provider_status === "groq_error"));
  }

  function responseText(data) {
    if (isFailed(data)) {
      return clientSafeError(data.error || data.provider_message);
    }
    return data.response || "The assistant couldn't complete this response. Please try again.";
  }

  function appendMessage(role, text) {
    if (!messagesEl) return;
    var row = document.createElement("div");
    row.className = "message-row " + (role === "user" ? "user" : "assistant");
    var bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function clearMessages() {
    if (messagesEl) messagesEl.innerHTML = "";
  }

  function connect() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;

    try {
      ws = new WebSocket(buildWsUrl());
    } catch (error) {
      setStatus("Live chat unavailable; messages will use the standard send method");
      return;
    }

    ws.onopen = function () {
      setStatus(connectedStatus());
    };

    ws.onmessage = function (event) {
      var data;
      try { data = JSON.parse(event.data); } catch (error) {
        setStatus("An invalid response was received. Please try again.");
        return;
      }
      recordProviderInfo(data);
      var failed = isFailed(data);
      if (failed) providerState.lastError = data.error || data.provider_message || "unknown provider error";
      else providerState.lastError = null;
      appendMessage("assistant", responseText(data));
      setStatus(failed ? "Response unavailable · please try again" : connectedStatus());
    };

    ws.onerror = function () {
      setStatus("Connection issue; trying to reconnect");
    };

    ws.onclose = function () {
      setStatus("Reconnecting…");
      if (reconnectTimer) clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connect, 1500);
    };
  }

  function claimSession() {
    if (!channel) return;
    channel.postMessage({ type: "claim", clientId: clientId, token: tabToken });
  }

  function rotateClientId(incomingToken) {
    // Deterministic tie-break so only one of two duplicated tabs rotates.
    if (tabToken >= incomingToken) return;
    if (ws) {
      try { ws.onclose = null; ws.close(); } catch (error) { /* ignore */ }
      ws = null;
    }
    persistClientId(crypto.randomUUID());
    clearMessages();
    connect();
    loadHistory();
    claimSession();
    setStatus("This tab now uses its own conversation.");
  }

  if (channel) {
    channel.onmessage = function (event) {
      var data = event.data;
      if (!data || data.type !== "claim") return;
      if (data.clientId === clientId && data.token !== tabToken) {
        rotateClientId(String(data.token));
      }
    };
  }

  function greetingText() {
    if (providerState.mode === "mock" || providerState.status === "mock") {
      return "Hello! I'm the demonstration assistant for Sparsh Beauty. This server is running in mock mode, so replies are fixed examples rather than AI answers. Once the Groq key is configured, I can hold a natural conversation about beauty services, packages and general beauty questions.";
    }
    return "Hello! I'm the AI assistant for Sparsh Beauty. I can help with services like facials, waxing, threading, hair and makeup, plus general beauty questions; this is a prototype demonstration, so live prices, appointment availability, bookings and payments are not connected or confirmed here.";
  }

  async function loadProviderStatus() {
    try {
      var response = await fetch(apiUrl("/health"), { headers: { "Accept": "application/json" } });
      if (!response.ok) return;
      var data = await response.json();
      providerState.mode = data.ai_provider_mode || providerState.mode;
      providerState.status = data.provider_status || providerState.status;
      providerState.label = data.provider_label || providerState.label;
      providerState.message = data.provider_message || providerState.message;
      renderProviderMode();
      setStatus(connectedStatus());
    } catch (error) { /* the chat still works without this probe */ }
  }

  async function loadHistory() {
    try {
      var response = await fetch(apiUrl("/chat/history/" + encodeURIComponent(clientId)), {
        headers: { "Accept": "application/json" }
      });
      if (!response.ok) throw new Error("history request failed");
      var data = await response.json();
      recordProviderInfo(data);
      var items = Array.isArray(data.messages) ? data.messages : [];
      clearMessages();
      if (items.length === 0) {
        appendMessage("assistant", greetingText());
      } else {
        items.forEach(function (item) {
          appendMessage(item.role === "user" ? "user" : "assistant", item.text);
        });
      }
      setStatus(connectedStatus());
    } catch (error) {
      setStatus("Couldn't load the conversation; new messages will still send.");
    }
  }

  async function sendMessage() {
    var message = inputEl ? inputEl.value.trim() : "";
    if (!message) return;

    appendMessage("user", message);
    inputEl.value = "";
    setStatus("Sending…");

    var payload = { client_id: clientId, message: message };

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return;
    }

    try {
      var response = await fetch(apiUrl("/chat/send"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!response.ok) throw new Error("server returned " + response.status);
      var data = await response.json();
      recordProviderInfo(data);
      var failed = isFailed(data);
      providerState.lastError = failed ? (data.error || data.provider_message || "unknown provider error") : null;
      appendMessage("assistant", responseText(data));
      setStatus(failed ? "Response unavailable · please try again" : connectedStatus());
    } catch (error) {
      providerState.lastError = String(error && error.message ? error.message : error);
      appendMessage("assistant", "I couldn't reach the assistant. Please try again.");
      setStatus("Couldn't send, please try again.");
    }
  }

  async function startNewConversation() {
    var previousId = clientId;
    if (ws) {
      try { ws.onclose = null; ws.close(); } catch (error) { /* ignore */ }
      ws = null;
    }

    persistClientId(crypto.randomUUID());
    clearMessages();
    providerState.lastError = null;

    var headers = { "Content-Type": "application/json" };
    try {
      await fetch(apiUrl("/chat/start"), {
        method: "POST",
        headers: headers,
        body: JSON.stringify({ client_id: previousId })
      });
    } catch (error) { /* ignore */ }
    try {
      await fetch(apiUrl("/chat/start"), {
        method: "POST",
        headers: headers,
        body: JSON.stringify({ client_id: clientId })
      });
    } catch (error) { /* ignore */ }

    connect();
    await loadHistory();
    claimSession();
    setStatus("New conversation started");
  }

  if (sendBtn) sendBtn.addEventListener("click", sendMessage);
  if (inputEl) {
    inputEl.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
      }
    });
  }
  if (newBtn) newBtn.addEventListener("click", startNewConversation);

  window.sendMessage = sendMessage;
  window.timPotterDebug = {
    getClientId: function () { return clientId; },
    getReadyState: function () { return ws ? ws.readyState : null; },
    getProviderStatus: function () { return Object.assign({}, providerState); },
    getConfig: function () { return Object.assign({}, CONFIG); },
    rotateClientId: rotateClientId
  };

  async function boot() {
    await loadProviderStatus();
    connect();
    await loadHistory();
    claimSession();
  }

  boot();
})();

