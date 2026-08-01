const chatWindow = document.getElementById("chatWindow");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const charCount = document.getElementById("charCount");
const quickChips = document.querySelectorAll(".quick-chip");

function scrollToBottom(force = false) {
  if (!chatWindow) return;

  const nearBottom =
    chatWindow.scrollHeight - chatWindow.scrollTop - chatWindow.clientHeight < 180;

  if (force || nearBottom) {
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function formatTime(date = new Date()) {
  return date.toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit"
  });
}

function updateCharCount() {
  if (!messageInput || !charCount) return;
  charCount.textContent = String(messageInput.value.length);
}

function autoResizeTextarea(el) {
  if (!el) return;
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 180) + "px";
}

function createBubble(role, text, time = formatTime()) {
  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;

  const meta = document.createElement("div");
  meta.className = "bubble-meta";

  const roleDiv = document.createElement("div");
  roleDiv.className = "bubble-role";
  roleDiv.textContent = role === "user" ? "You" : "MindCoach AI";

  const timeDiv = document.createElement("div");
  timeDiv.className = "bubble-time";
  timeDiv.textContent = time;

  meta.appendChild(roleDiv);
  meta.appendChild(timeDiv);

  const textDiv = document.createElement("div");
  textDiv.className = "bubble-text";
  textDiv.innerHTML = escapeHtml(text).replace(/\n/g, "<br>");

  bubble.appendChild(meta);
  bubble.appendChild(textDiv);

  return bubble;
}

function addMessage(role, text) {
  if (!chatWindow) return;
  const bubble = createBubble(role, text);
  chatWindow.appendChild(bubble);
  scrollToBottom(true);
}

function addTyping() {
  if (!chatWindow) return;

  const bubble = document.createElement("div");
  bubble.className = "bubble assistant";
  bubble.id = "typingBubble";

  const meta = document.createElement("div");
  meta.className = "bubble-meta";

  const roleDiv = document.createElement("div");
  roleDiv.className = "bubble-role";
  roleDiv.textContent = "MindCoach AI";

  const timeDiv = document.createElement("div");
  timeDiv.className = "bubble-time";
  timeDiv.textContent = "Now";

  meta.appendChild(roleDiv);
  meta.appendChild(timeDiv);

  const textDiv = document.createElement("div");
  textDiv.className = "bubble-text";
  textDiv.textContent = "Typing…";

  bubble.appendChild(meta);
  bubble.appendChild(textDiv);
  chatWindow.appendChild(bubble);
  scrollToBottom(true);
}

function removeTyping() {
  const bubble = document.getElementById("typingBubble");
  if (bubble) bubble.remove();
}

function setComposerDisabled(disabled) {
  if (messageInput) messageInput.disabled = disabled;
  if (sendBtn) sendBtn.disabled = disabled;
  quickChips.forEach((btn) => (btn.disabled = disabled));
}

if (chatWindow) {
  scrollToBottom(true);
}

if (messageInput) {
  updateCharCount();
  autoResizeTextarea(messageInput);

  messageInput.addEventListener("input", () => {
    updateCharCount();
    autoResizeTextarea(messageInput);
  });

  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm?.requestSubmit();
    }
  });
}

quickChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    if (!messageInput || !chatForm) return;
    messageInput.value = chip.dataset.prompt || "";
    updateCharCount();
    autoResizeTextarea(messageInput);
    messageInput.focus();
  });
});

if (chatForm) {
  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();

    const message = messageInput.value.trim();
    if (!message) return;

    addMessage("user", message);
    messageInput.value = "";
    updateCharCount();
    autoResizeTextarea(messageInput);

    setComposerDisabled(true);
    addTyping();

    try {
      const response = await fetch(window.APP_STATE.chatUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ message })
      });

      const data = await response.json();

      removeTyping();
      addMessage("assistant", data.reply || "Sorry, something went wrong.");
    } catch (error) {
      removeTyping();
      addMessage("assistant", "Network error. Please try again.");
      console.error(error);
    } finally {
      setComposerDisabled(false);
      messageInput.focus();
      scrollToBottom(true);
    }
  });
}