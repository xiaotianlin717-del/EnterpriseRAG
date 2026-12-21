<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import request from '../api'
import {
  deleteConversationApi,
  getConversationApi,
  getConversationsApi,
  type ConversationItem,
  type ConversationMessage,
} from '../api/conversations'

interface RAGSource {
  source_index?: number
  chunk_id?: string
  document_id?: number
  filename?: string
  chunk_index?: number
  content?: string
  distance?: number
  similarity?: number
  [key: string]: unknown
}

interface TokenUsage {
  prompt_tokens?: number
  completion_tokens?: number
  total_tokens?: number
  [key: string]: unknown
}

interface RAGAskResponse {
  conversation_id: number
  question: string
  answer: string
  model: string
  retrieval_count: number
  sources: RAGSource[]
  usage: TokenUsage
}

interface ChatMessage {
  id: number | string
  conversation_id?: number
  role: 'user' | 'assistant'
  content: string
  sources?: RAGSource[]
  model?: string | null
  token_usage?: TokenUsage | null
  created_at: string
}

const conversations = ref<ConversationItem[]>([])
const activeConversationId = ref<number | null>(null)
const messages = ref<ChatMessage[]>([])
const question = ref('')
const loading = ref(false)
const listLoading = ref(false)
const detailLoading = ref(false)
const messagesContainer = ref<HTMLElement | null>(null)

const topK = ref(5)
const minSimilarity = ref(0)
const temperature = ref(0.2)
const historyTurns = ref(10)
const REQUEST_TIMEOUT = 120000

const activeConversation = computed(() =>
  conversations.value.find((item) => item.id === activeConversationId.value) ?? null,
)

const canSend = computed(() =>
  question.value.trim().length > 0 && !loading.value && !detailLoading.value,
)

function renderMarkdown(content: string) {
  const html = marked.parse(content || '', {
    gfm: true,
    breaks: true,
  }) as string

  return DOMPurify.sanitize(html)
}

function formatTime(value: string) {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function formatUsage(value: unknown) {
  if (value === null || value === undefined || value === '') return '-'
  return String(value)
}

function getErrorMessage(error: any) {
  return (
    error?.response?.data?.detail ||
    error?.response?.data?.error?.message ||
    error?.message ||
    '请求失败，请稍后重试'
  )
}

async function scrollToBottom() {
  await nextTick()
  if (messagesContainer.value) {
    messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
  }
}

async function loadConversations(silent = false) {
  if (!silent) listLoading.value = true

  try {
    const response = await getConversationsApi({ skip: 0, limit: 50 })
    conversations.value = response.data.items ?? []
  } catch (error) {
    ElMessage.error(`加载会话列表失败：${getErrorMessage(error)}`)
  } finally {
    if (!silent) listLoading.value = false
  }
}

async function selectConversation(id: number) {
  if (loading.value || detailLoading.value) return

  activeConversationId.value = id
  question.value = ''
  detailLoading.value = true

  try {
    const response = await getConversationApi(id)
    messages.value = (response.data.messages ?? []).map((item: ConversationMessage) => ({
      id: item.id,
      conversation_id: item.conversation_id,
      role: item.role,
      content: item.content,
      sources: (item.sources ?? []) as RAGSource[],
      model: item.model,
      token_usage: (item.token_usage ?? null) as TokenUsage | null,
      created_at: item.created_at,
    }))
    await scrollToBottom()
  } catch (error) {
    ElMessage.error(`加载会话失败：${getErrorMessage(error)}`)
    activeConversationId.value = null
    messages.value = []
  } finally {
    detailLoading.value = false
  }
}

function startNewConversation() {
  if (loading.value || detailLoading.value) return
  activeConversationId.value = null
  messages.value = []
  question.value = ''
}

async function deleteConversation(id: number) {
  if (loading.value || detailLoading.value) return

  try {
    await ElMessageBox.confirm(
      '删除后，该会话中的历史消息也会一起删除。',
      '删除会话',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning',
      },
    )

    await deleteConversationApi(id)
    ElMessage.success('会话已删除')

    if (activeConversationId.value === id) {
      activeConversationId.value = null
      messages.value = []
      question.value = ''
    }

    await loadConversations(true)

    if (activeConversationId.value === null && conversations.value.length > 0) {
      await selectConversation(conversations.value[0].id)
    }
  } catch (error: any) {
    if (error === 'cancel' || error === 'close') return
    ElMessage.error(`删除会话失败：${getErrorMessage(error)}`)
  }
}

async function handleAsk() {
  const text = question.value.trim()
  if (!text || loading.value || detailLoading.value) return

  if (text.length > 4000) {
    ElMessage.warning('问题长度最多为 4000 个字符')
    return
  }

  loading.value = true
  question.value = ''

  const temporaryUserId = `user-${Date.now()}`
  messages.value.push({
    id: temporaryUserId,
    conversation_id: activeConversationId.value ?? undefined,
    role: 'user',
    content: text,
    created_at: new Date().toISOString(),
  })
  await scrollToBottom()

  try {
    const response = await request.post<RAGAskResponse>(
      '/chat/ask',
      {
        question: text,
        conversation_id: activeConversationId.value,
        history_turns: historyTurns.value,
        top_k: topK.value,
        min_similarity: minSimilarity.value,
        temperature: temperature.value,
      },
      { timeout: REQUEST_TIMEOUT },
    )

    const data = response.data
    activeConversationId.value = data.conversation_id

    messages.value.push({
      id: `assistant-${Date.now()}`,
      conversation_id: data.conversation_id,
      role: 'assistant',
      content: data.answer,
      sources: Array.isArray(data.sources) ? data.sources : [],
      model: data.model,
      token_usage: data.usage ?? {},
      created_at: new Date().toISOString(),
    })

    await loadConversations(true)
    await scrollToBottom()
  } catch (error: any) {
    messages.value = messages.value.filter((item) => item.id !== temporaryUserId)
    question.value = text
    ElMessage.error(getErrorMessage(error))
  } finally {
    loading.value = false
    await scrollToBottom()
  }
}

function useExample(text: string) {
  question.value = text
}

onMounted(async () => {
  await loadConversations()
  if (conversations.value.length > 0) {
    await selectConversation(conversations.value[0].id)
  }
})
</script>

<template>
  <div class="chat-workspace">
    <aside class="conversation-sidebar">
      <div class="sidebar-heading">
        <div class="brand-mark">R</div>
        <div class="brand-copy">
          <strong>EnterpriseRAG</strong>
          <span>知识库助手</span>
        </div>
      </div>

      <el-button class="new-chat-button" type="primary" @click="startNewConversation">
        <span class="button-plus">＋</span>
        新建会话
      </el-button>

      <div class="history-heading">
        <span>历史会话</span>
        <span class="history-count">{{ conversations.length }}</span>
      </div>

      <div v-loading="listLoading" class="conversation-list">
        <div v-if="conversations.length === 0 && !listLoading" class="history-empty">
          暂无历史会话
        </div>

        <div
          v-for="item in conversations"
          :key="item.id"
          class="conversation-row"
          :class="{ active: activeConversationId === item.id }"
          @click="selectConversation(item.id)"
        >
          <div class="conversation-main">
            <span class="conversation-icon">▤</span>
            <div class="conversation-copy">
              <span class="conversation-title">{{ item.title }}</span>
              <span class="conversation-time">{{ formatTime(item.updated_at) }}</span>
            </div>
          </div>
          <el-button
            class="delete-button"
            text
            type="danger"
            title="删除会话"
            :disabled="loading || detailLoading"
            @click.stop="deleteConversation(item.id)"
          >
            ×
          </el-button>
        </div>
      </div>

      <div class="sidebar-footer">
        <span class="status-dot"></span>
        <span>知识库问答服务</span>
      </div>
    </aside>

    <main class="chat-main">
      <header class="chat-header">
        <div>
          <div class="chat-title">{{ activeConversation?.title || '新对话' }}</div>
          <div class="chat-subtitle">基于企业知识库的智能检索与问答</div>
        </div>
        <el-tag effect="plain" type="success">RAG 已启用</el-tag>
      </header>

      <section ref="messagesContainer" class="messages-area">
        <div v-if="detailLoading" class="conversation-loading">
          <el-skeleton :rows="5" animated />
        </div>

        <div v-else-if="messages.length === 0" class="welcome-state">
          <div class="welcome-icon">R</div>
          <h2>企业知识库助手</h2>
          <p>输入问题，AI 将检索知识库并结合上下文生成回答。</p>
          <div class="example-list">
            <button @click="useExample('这个项目使用了哪些主要技术依赖？')">
              <span>⌘</span> 项目技术依赖
            </button>
            <button @click="useExample('请介绍项目的整体架构。')">
              <span>▦</span> 项目整体架构
            </button>
            <button @click="useExample('请总结知识库中的核心内容。')">
              <span>✧</span> 核心内容总结
            </button>
          </div>
        </div>

        <div v-else class="message-list">
          <article
            v-for="message in messages"
            :key="message.id"
            class="message-row"
            :class="message.role"
          >
            <div class="message-avatar" :class="message.role">
              {{ message.role === 'user' ? '我' : 'AI' }}
            </div>

            <div class="message-body">
              <div class="message-meta">
                <strong>{{ message.role === 'user' ? '你' : 'EnterpriseRAG' }}</strong>
                <span>{{ formatTime(message.created_at) }}</span>
                <el-tag v-if="message.model" size="small" effect="plain">
                  {{ message.model }}
                </el-tag>
              </div>

              <div v-if="message.role === 'user'" class="user-message-content">
                {{ message.content }}
              </div>
              <div
                v-else
                class="assistant-message-content markdown-body"
                v-html="renderMarkdown(message.content)"
              />

              <div v-if="message.role === 'assistant' && message.sources?.length" class="message-extra">
                <el-collapse>
                  <el-collapse-item :name="String(message.id)">
                    <template #title>
                      <span class="source-heading">引用来源（{{ message.sources.length }}）</span>
                    </template>
                    <div class="source-list">
                      <div
                        v-for="(source, index) in message.sources"
                        :key="source.chunk_id || index"
                        class="source-card"
                      >
                        <div class="source-card-heading">
                          <strong>{{ source.filename || `知识片段 ${index + 1}` }}</strong>
                          <el-tag size="small" effect="plain">
                            相似度 {{ typeof source.similarity === 'number' ? source.similarity.toFixed(3) : '-' }}
                          </el-tag>
                        </div>
                        <div class="source-meta">
                          文档 ID：{{ source.document_id ?? '-' }}
                          <span>·</span>
                          片段：{{ source.chunk_index ?? '-' }}
                        </div>
                        <pre v-if="source.content" class="source-content">{{ source.content }}</pre>
                      </div>
                    </div>
                  </el-collapse-item>
                </el-collapse>
              </div>

              <div
                v-if="message.role === 'assistant' && message.token_usage"
                class="usage-line"
              >
                <span>输入 {{ formatUsage(message.token_usage.prompt_tokens) }}</span>
                <span>输出 {{ formatUsage(message.token_usage.completion_tokens) }}</span>
                <span>总计 {{ formatUsage(message.token_usage.total_tokens) }} Tokens</span>
              </div>
            </div>
          </article>

          <div v-if="loading" class="thinking-row">
            <div class="message-avatar assistant">AI</div>
            <div class="thinking-bubble">
              <span class="thinking-dot"></span>
              <span class="thinking-dot"></span>
              <span class="thinking-dot"></span>
              <span>正在检索知识库并生成回答</span>
            </div>
          </div>
        </div>
      </section>

      <footer class="composer-area">
        <el-collapse class="settings-collapse">
          <el-collapse-item title="检索参数设置" name="settings">
            <div class="settings-grid">
              <label>
                <span>检索数量 Top K</span>
                <el-input-number v-model="topK" :min="1" :max="20" :disabled="loading" />
              </label>
              <label>
                <span>最低相似度</span>
                <el-input-number
                  v-model="minSimilarity"
                  :min="0"
                  :max="1"
                  :step="0.05"
                  :precision="2"
                  :disabled="loading"
                />
              </label>
              <label>
                <span>Temperature</span>
                <el-input-number
                  v-model="temperature"
                  :min="0"
                  :max="2"
                  :step="0.1"
                  :precision="1"
                  :disabled="loading"
                />
              </label>
              <label>
                <span>历史轮数</span>
                <el-input-number
                  v-model="historyTurns"
                  :min="0"
                  :max="50"
                  :step="1"
                  :disabled="loading"
                />
              </label>
            </div>
          </el-collapse-item>
        </el-collapse>

        <div class="composer-box">
          <el-input
            v-model="question"
            type="textarea"
            :autosize="{ minRows: 2, maxRows: 7 }"
            maxlength="4000"
            resize="none"
            :disabled="loading || detailLoading"
            placeholder="输入问题，按 Ctrl + Enter 发送…"
            @keydown.ctrl.enter.prevent="handleAsk"
            @keydown.meta.enter.prevent="handleAsk"
          />
          <div class="composer-toolbar">
            <span>回答基于当前账号可访问的知识库文档</span>
            <el-button
              type="primary"
              :loading="loading"
              :disabled="!canSend"
              @click="handleAsk"
            >
              发送 ↗
            </el-button>
          </div>
        </div>
      </footer>
    </main>
  </div>
</template>

<style scoped>
.chat-workspace {
  display: grid;
  grid-template-columns: 260px minmax(0, 1fr);
  width: 100%;
  height: calc(100vh - 40px);
  min-height: 620px;
  overflow: hidden;
  color: #1f2937;
  background: #f8fafc;
  text-align: left;
  border: 1px solid #e8edf3;
  border-radius: 14px;
}

.conversation-sidebar {
  display: flex;
  min-width: 0;
  flex-direction: column;
  padding: 22px 14px 14px;
  background: #fff;
  border-right: 1px solid #e8edf3;
}

.sidebar-heading {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 0 7px 22px;
}

.brand-mark,
.welcome-icon {
  display: grid;
  flex: 0 0 auto;
  place-items: center;
  width: 38px;
  height: 38px;
  color: #fff;
  font-size: 19px;
  font-weight: 700;
  background: #315efb;
  border-radius: 11px;
}

.brand-copy,
.conversation-copy {
  display: flex;
  min-width: 0;
  flex-direction: column;
}

.brand-copy strong {
  color: #172033;
  font-size: 15px;
}

.brand-copy span {
  margin-top: 3px;
  color: #94a3b8;
  font-size: 12px;
}

.new-chat-button {
  width: 100%;
  height: 40px;
  margin-bottom: 26px;
  border-radius: 8px;
}

.button-plus {
  margin-right: 7px;
  font-size: 18px;
}

.history-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 8px 10px;
  color: #94a3b8;
  font-size: 12px;
  font-weight: 600;
}

.history-count {
  padding: 2px 7px;
  color: #64748b;
  background: #f1f5f9;
  border-radius: 10px;
}

.conversation-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
}

.history-empty {
  padding: 24px 8px;
  color: #a0aabb;
  font-size: 13px;
  text-align: center;
}

.conversation-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  min-height: 58px;
  margin: 3px 0;
  padding: 8px 6px 8px 9px;
  cursor: pointer;
  border-radius: 8px;
  transition: background 0.15s ease;
}

.conversation-row:hover,
.conversation-row.active {
  background: #f0f4ff;
}

.conversation-main {
  display: flex;
  min-width: 0;
  align-items: center;
  gap: 9px;
}

.conversation-icon {
  color: #8290a5;
  font-size: 17px;
}

.conversation-copy {
  gap: 4px;
}

.conversation-title {
  overflow: hidden;
  max-width: 165px;
  color: #334155;
  font-size: 13px;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.conversation-time {
  color: #a0aabb;
  font-size: 11px;
}

.delete-button {
  flex: 0 0 auto;
  width: 25px;
  height: 25px;
  padding: 0;
  font-size: 18px;
  opacity: 0;
}

.conversation-row:hover .delete-button,
.conversation-row.active .delete-button {
  opacity: 1;
}

.sidebar-footer {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 15px 8px 3px;
  color: #94a3b8;
  font-size: 11px;
  border-top: 1px solid #eef2f6;
}

.status-dot {
  width: 7px;
  height: 7px;
  background: #22c55e;
  border-radius: 50%;
}

.chat-main {
  display: flex;
  min-width: 0;
  min-height: 0;
  flex-direction: column;
  background: #f8fafc;
}

.chat-header {
  display: flex;
  flex: 0 0 auto;
  align-items: center;
  justify-content: space-between;
  min-height: 75px;
  padding: 12px 28px;
  background: #fff;
  border-bottom: 1px solid #e8edf3;
}

.chat-title {
  color: #172033;
  font-size: 16px;
  font-weight: 650;
}

.chat-subtitle {
  margin-top: 5px;
  color: #94a3b8;
  font-size: 12px;
}

.messages-area {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 28px max(28px, calc((100% - 850px) / 2));
  scroll-behavior: smooth;
}

.conversation-loading {
  max-width: 820px;
  margin: 20px auto;
}

.welcome-state {
  display: flex;
  min-height: 100%;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 30px 15px;
  text-align: center;
}

.welcome-icon {
  width: 54px;
  height: 54px;
  font-size: 25px;
  border-radius: 16px;
  box-shadow: 0 8px 22px rgb(49 94 251 / 18%);
}

.welcome-state h2 {
  margin: 19px 0 8px;
  color: #172033;
  font-size: 23px;
  font-weight: 650;
}

.welcome-state p {
  color: #8491a5;
  font-size: 13px;
}

.example-list {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 10px;
  margin-top: 27px;
}

.example-list button {
  padding: 10px 13px;
  color: #475569;
  font: inherit;
  font-size: 12px;
  cursor: pointer;
  background: #fff;
  border: 1px solid #e3e9f2;
  border-radius: 8px;
}

.example-list button:hover {
  color: #315efb;
  border-color: #b9c9ff;
}

.example-list button span {
  margin-right: 5px;
  color: #315efb;
}

.message-list {
  display: flex;
  max-width: 850px;
  flex-direction: column;
  gap: 28px;
  margin: 0 auto;
}

.message-row,
.thinking-row {
  display: flex;
  align-items: flex-start;
  gap: 12px;
}

.message-avatar {
  display: grid;
  flex: 0 0 auto;
  place-items: center;
  width: 32px;
  height: 32px;
  color: #315efb;
  font-size: 11px;
  font-weight: 700;
  background: #e8eeff;
  border-radius: 10px;
}

.message-avatar.user {
  color: #fff;
  background: #64748b;
}

.message-body {
  min-width: 0;
  flex: 1;
}

.message-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
  min-height: 30px;
  margin-bottom: 7px;
}

.message-meta strong {
  color: #334155;
  font-size: 13px;
}

.message-meta > span {
  color: #a0aabb;
  font-size: 11px;
}

.user-message-content,
.assistant-message-content {
  color: #334155;
  font-size: 14px;
  line-height: 1.85;
  overflow-wrap: anywhere;
}

.user-message-content {
  display: inline-block;
  max-width: 100%;
  padding: 11px 15px;
  white-space: pre-wrap;
  background: #eaf0ff;
  border-radius: 4px 12px 12px 12px;
}

.assistant-message-content {
  padding: 1px 0;
}

.markdown-body :deep(h1),
.markdown-body :deep(h2),
.markdown-body :deep(h3),
.markdown-body :deep(h4) {
  margin: 18px 0 9px;
  color: #1e293b;
  font-weight: 650;
}

.markdown-body :deep(p) {
  margin: 9px 0;
}

.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  padding-left: 24px;
  margin: 9px 0;
}

.markdown-body :deep(li) {
  margin: 4px 0;
}

.markdown-body :deep(code) {
  padding: 2px 5px;
  color: #315efb;
  font-size: 0.9em;
  background: #eef2ff;
  border-radius: 4px;
}

.markdown-body :deep(pre) {
  overflow-x: auto;
  padding: 14px 16px;
  color: #e2e8f0;
  background: #17233c;
  border-radius: 9px;
}

.markdown-body :deep(pre code) {
  padding: 0;
  color: inherit;
  background: transparent;
}

.markdown-body :deep(blockquote) {
  margin: 12px 0;
  padding: 7px 14px;
  color: #64748b;
  background: #f1f5f9;
  border-left: 3px solid #94a3b8;
}

.markdown-body :deep(table) {
  display: block;
  max-width: 100%;
  overflow-x: auto;
  border-collapse: collapse;
}

.markdown-body :deep(th),
.markdown-body :deep(td) {
  padding: 8px 11px;
  border: 1px solid #e2e8f0;
}

.markdown-body :deep(th) {
  background: #f1f5f9;
}

.markdown-body :deep(a) {
  color: #315efb;
}

.message-extra {
  margin-top: 13px;
  border: 1px solid #e7edf5;
  border-radius: 8px;
}

.message-extra :deep(.el-collapse) {
  border: 0;
}

.message-extra :deep(.el-collapse-item__header) {
  height: 39px;
  padding: 0 12px;
  color: #64748b;
  font-size: 12px;
  background: #fff;
  border: 0;
}

.message-extra :deep(.el-collapse-item__wrap) {
  border: 0;
}

.message-extra :deep(.el-collapse-item__content) {
  padding: 0 12px 12px;
}

.source-heading {
  color: #475569;
  font-weight: 600;
}

.source-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.source-card {
  padding: 11px;
  background: #f8fafc;
  border: 1px solid #e8edf3;
  border-radius: 7px;
}

.source-card-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.source-card-heading strong {
  overflow: hidden;
  color: #334155;
  font-size: 12px;
  text-overflow: ellipsis;
}

.source-meta {
  margin-top: 6px;
  color: #94a3b8;
  font-size: 11px;
}

.source-content {
  max-height: 180px;
  overflow: auto;
  margin: 9px 0 0;
  padding: 9px;
  color: #475569;
  font-family: inherit;
  font-size: 12px;
  line-height: 1.7;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  background: #fff;
  border-radius: 5px;
}

.usage-line {
  display: flex;
  flex-wrap: wrap;
  gap: 13px;
  margin-top: 9px;
  color: #a0aabb;
  font-size: 10px;
}

.thinking-row {
  margin-top: -10px;
}

.thinking-bubble {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 9px 12px;
  color: #94a3b8;
  font-size: 12px;
  background: #fff;
  border: 1px solid #e8edf3;
  border-radius: 8px;
}

.thinking-dot {
  width: 5px;
  height: 5px;
  background: #315efb;
  border-radius: 50%;
  animation: pulse 1s infinite ease-in-out;
}

.thinking-dot:nth-child(2) { animation-delay: 0.15s; }
.thinking-dot:nth-child(3) { animation-delay: 0.3s; margin-right: 4px; }

@keyframes pulse {
  0%, 80%, 100% { opacity: 0.35; transform: translateY(0); }
  40% { opacity: 1; transform: translateY(-3px); }
}

.composer-area {
  flex: 0 0 auto;
  padding: 8px 28px 20px;
  background: #f8fafc;
}

.settings-collapse {
  max-width: 850px;
  margin: 0 auto 8px;
  border: 0;
}

.settings-collapse :deep(.el-collapse-item__header) {
  height: 30px;
  color: #94a3b8;
  font-size: 11px;
  background: transparent;
  border: 0;
}

.settings-collapse :deep(.el-collapse-item__wrap) {
  background: transparent;
  border: 0;
}

.settings-collapse :deep(.el-collapse-item__content) {
  padding-bottom: 10px;
}

.settings-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}

.settings-grid label {
  display: flex;
  min-width: 0;
  flex-direction: column;
  gap: 5px;
  color: #64748b;
  font-size: 11px;
}

.settings-grid :deep(.el-input-number) {
  width: 100%;
}

.composer-box {
  max-width: 850px;
  margin: 0 auto;
  padding: 12px 14px 9px;
  background: #fff;
  border: 1px solid #dfe6ef;
  border-radius: 12px;
  box-shadow: 0 4px 15px rgb(15 23 42 / 4%);
}

.composer-box :deep(.el-textarea__inner) {
  padding: 4px 2px;
  color: #334155;
  font-size: 14px;
  line-height: 1.7;
  box-shadow: none;
}

.composer-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-top: 8px;
}

.composer-toolbar > span {
  color: #a0aabb;
  font-size: 10px;
}

.composer-toolbar .el-button {
  min-width: 88px;
  border-radius: 7px;
}

@media (max-width: 900px) {
  .chat-workspace {
    grid-template-columns: 215px minmax(0, 1fr);
  }

  .messages-area {
    padding-right: 18px;
    padding-left: 18px;
  }

  .composer-area {
    padding-right: 18px;
    padding-left: 18px;
  }

  .settings-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 640px) {
  .chat-workspace {
    grid-template-columns: 1fr;
    grid-template-rows: auto minmax(0, 1fr);
    height: calc(100vh - 24px);
    min-height: 560px;
    border-radius: 8px;
  }

  .conversation-sidebar {
    display: flex;
    flex-direction: row;
    align-items: center;
    gap: 8px;
    min-height: 58px;
    padding: 7px 9px;
    overflow: hidden;
    border-right: 0;
    border-bottom: 1px solid #e8edf3;
  }

  .sidebar-heading,
  .history-heading,
  .sidebar-footer {
    display: none;
  }

  .new-chat-button {
    flex: 0 0 auto;
    width: auto;
    height: 36px;
    margin: 0;
  }

  .conversation-list {
    display: flex;
    flex: 1;
    min-width: 0;
    flex-direction: row;
    gap: 5px;
    overflow-x: auto;
    overflow-y: hidden;
  }

  .conversation-row {
    flex: 0 0 155px;
    min-height: 40px;
    margin: 0;
    padding: 4px 6px;
  }

  .conversation-title {
    max-width: 105px;
  }

  .delete-button {
    opacity: 1;
  }

  .chat-header {
    min-height: 64px;
    padding: 10px 14px;
  }

  .messages-area {
    padding: 18px 13px;
  }

  .composer-area {
    padding: 6px 12px 12px;
  }

  .settings-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .example-list {
    flex-direction: column;
    width: min(100%, 260px);
  }
}
</style>