import React, { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import {
  ArrowUp,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileText,
  FolderUp,
  Loader2,
  Lock,
  Menu,
  Moon,
  Plus,
  ShieldCheck,
  Sparkles,
  Square,
  Sun,
  Trash2,
  X,
} from 'lucide-react'
import { KoraLogo } from './components/KoraLogo'

const STARTER_PROMPTS = [
  'Summarize the main takeaways from these documents',
  'What are the key definitions and formulas covered?',
  'Explain the core concepts in simple terms',
]

export default function App() {
  const [darkMode, setDarkMode] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [conversations, setConversations] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [messages, setMessages] = useState([])
  const [documents, setDocuments] = useState([])

  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [isDragging, setIsDragging] = useState(false)

  const [localOnly, setLocalOnly] = useState(true)
  const [provider, setProvider] = useState('gemini')
  const [systemStatus, setSystemStatus] = useState(null)

  const [activeCitations, setActiveCitations] = useState(null)
  const [expandedTraceId, setExpandedTraceId] = useState(null)
  const [toast, setToast] = useState(null)

  const fileInputRef = useRef(null)
  const chatEndRef = useRef(null)
  const abortControllerRef = useRef(null)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
  }, [darkMode])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isSending])

  const showToast = (text, isError = false) => {
    setToast({ text, isError })
    setTimeout(() => setToast(null), 3500)
  }

  const loadSystemStatus = async () => {
    try {
      const res = await fetch('/api/system/status')
      if (res.ok) {
        const data = await res.json()
        setSystemStatus(data)
        if (data.ollama_running) {
          setProvider('ollama')
        } else {
          setProvider(data.default_provider || 'gemini')
        }
      }
    } catch {
      // ignore on boot
    }
  }

  const loadConversations = async (selectFirst = false) => {
    const res = await fetch('/api/conversations')
    if (!res.ok) return
    const list = await res.json()
    setConversations(list)
    if (selectFirst) {
      if (list.length > 0) {
        await openConversation(list[0].id)
      } else {
        await handleNewChat()
      }
    }
  }

  const openConversation = async (id) => {
    abortControllerRef.current?.abort()
    setActiveId(id)
    setActiveCitations(null)
    const res = await fetch(`/api/conversations/${id}`)
    if (!res.ok) return
    const data = await res.json()
    setMessages(data.messages || [])
    setDocuments(data.documents || [])
  }

  const handleNewChat = async () => {
    abortControllerRef.current?.abort()
    const res = await fetch('/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: 'New chat' }),
    })
    if (!res.ok) return
    const created = await res.json()
    setConversations((prev) => [created, ...prev])
    setActiveId(created.id)
    setMessages([])
    setDocuments([])
    setActiveCitations(null)
  }

  const handleDeleteConversation = async (e, id) => {
    e.stopPropagation()
    await fetch(`/api/conversations/${id}`, { method: 'DELETE' })
    const remaining = conversations.filter((c) => c.id !== id)
    setConversations(remaining)
    if (activeId === id) {
      if (remaining.length > 0) {
        await openConversation(remaining[0].id)
      } else {
        await handleNewChat()
      }
    }
    showToast('Conversation deleted')
  }

  useEffect(() => {
    loadSystemStatus()
    loadConversations(true)
  }, [])

  const uploadFiles = async (fileList) => {
    if (!fileList || fileList.length === 0 || !activeId) return
    setIsUploading(true)
    const formData = new FormData()
    Array.from(fileList).forEach((f) => formData.append('files', f))

    try {
      const res = await fetch(`/api/conversations/${activeId}/ingest`, {
        method: 'POST',
        body: formData,
      })
      const data = await res.json()
      if (!res.ok) {
        showToast(data.detail || 'Could not process file', true)
      } else {
        setDocuments((prev) => [...data.documents, ...prev])
        showToast(`Added ${data.documents.length} document(s) to this chat`)
      }
    } catch {
      showToast('Upload failed — check backend connection', true)
    } finally {
      setIsUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleDeleteDoc = async (docId) => {
    if (!activeId) return
    const res = await fetch(`/api/conversations/${activeId}/documents/${docId}`, {
      method: 'DELETE',
    })
    if (res.ok) {
      setDocuments((prev) => prev.filter((d) => d.id !== docId))
      showToast('Document removed from this chat')
    }
  }

  const handleClearDocs = async () => {
    if (!activeId || documents.length === 0) return
    const res = await fetch(`/api/conversations/${activeId}/documents`, {
      method: 'DELETE',
    })
    if (res.ok) {
      setDocuments([])
      showToast('Cleared all documents in this chat')
    }
  }

  const handleClearAllStoredChunks = async () => {
    const res = await fetch('/api/system/clear-all-chunks', { method: 'POST' })
    if (res.ok) {
      setDocuments([])
      showToast('All stored document chunks wiped')
    }
  }

  const handleStop = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
  }

  const handleSend = async (overrideText) => {
    const queryText = (overrideText ?? input).trim()
    if (!queryText || !activeId || isSending) return

    if (!overrideText) setInput('')
    const tempUser = { id: `tmp-${Date.now()}`, role: 'user', content: queryText }
    setMessages((prev) => [...prev, tempUser])
    setIsSending(true)

    const controller = new AbortController()
    abortControllerRef.current = controller

    try {
      const res = await fetch(`/api/conversations/${activeId}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          query: queryText,
          local_only: localOnly,
          provider,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        showToast(data.detail || 'Something went wrong', true)
        setMessages((prev) => prev.filter((m) => m.id !== tempUser.id))
      } else {
        setMessages((prev) => [
          ...prev.filter((m) => m.id !== tempUser.id),
          data.user_message,
          data.assistant_message,
        ])
        setConversations((prev) =>
          prev.map((c) => (c.id === activeId ? { ...c, title: data.title } : c)),
        )
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        showToast('Query stopped')
        setInput((prev) => prev || queryText)
      } else {
        showToast('Could not reach backend server', true)
      }
      setMessages((prev) => prev.filter((m) => m.id !== tempUser.id))
    } finally {
      abortControllerRef.current = null
      setIsSending(false)
    }
  }

  const activeConv = conversations.find((c) => c.id === activeId)

  return (
    <div className="flex h-screen w-full overflow-hidden bg-[#FAFAF9] text-stone-900 dark:bg-[#0C0D10] dark:text-stone-100">
      {/* Sidebar */}
      <aside
        className={`${
          sidebarOpen ? 'w-72' : 'w-0'
        } flex-shrink-0 overflow-hidden border-r border-stone-200/80 bg-[#F4F3F0] transition-all duration-200 dark:border-stone-800 dark:bg-[#12141A]`}
      >
        <div className="flex h-full w-72 flex-col justify-between p-4">
          {/* Top Brand + New Chat */}
          <div>
            <div className="mb-5 flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <KoraLogo size={30} />
                <div>
                  <span className="text-base font-semibold tracking-tight">Kora</span>
                  <span className="ml-1.5 rounded-full bg-amber-600/10 px-2 py-0.5 text-[10px] font-medium text-amber-700 dark:bg-amber-500/15 dark:text-amber-400">
                    Private
                  </span>
                </div>
              </div>
              <button
                onClick={() => setDarkMode((d) => !d)}
                className="rounded-lg p-1.5 text-stone-500 hover:bg-stone-200/70 dark:text-stone-400 dark:hover:bg-stone-800"
                title="Toggle appearance"
              >
                {darkMode ? <Sun size={16} /> : <Moon size={16} />}
              </button>
            </div>

            <button
              onClick={handleNewChat}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-stone-900 px-3.5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-stone-800 dark:bg-stone-100 dark:text-stone-900 dark:hover:bg-white"
            >
              <Plus size={16} />
              New chat
            </button>

            <div className="mt-6">
              <p className="mb-2 px-2 text-xs font-medium uppercase tracking-wider text-stone-400 dark:text-stone-500">
                Recent chats
              </p>
              <div className="max-h-[44vh] space-y-1 overflow-y-auto pr-1">
                {conversations.map((conv) => (
                  <div
                    key={conv.id}
                    onClick={() => openConversation(conv.id)}
                    className={`group flex cursor-pointer items-center justify-between rounded-lg px-2.5 py-2 text-sm transition ${
                      conv.id === activeId
                        ? 'bg-white font-medium text-stone-900 shadow-xs dark:bg-stone-800/90 dark:text-white'
                        : 'text-stone-600 hover:bg-stone-200/60 dark:text-stone-400 dark:hover:bg-stone-800/50'
                    }`}
                  >
                    <span className="truncate pr-2">{conv.title}</span>
                    <button
                      onClick={(e) => handleDeleteConversation(e, conv.id)}
                      className="opacity-0 transition group-hover:opacity-100 text-stone-400 hover:text-red-600 dark:hover:text-red-400"
                      title="Delete chat"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Bottom Privacy & Storage Panel */}
          <div className="space-y-2.5 border-t border-stone-200/80 pt-3.5 dark:border-stone-800">
            <div className="rounded-xl border border-stone-200/90 bg-white p-3 dark:border-stone-800 dark:bg-[#171921]">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-xs font-medium">
                  <Lock size={14} className="text-amber-600 dark:text-amber-400" />
                  <span>Local-only answers</span>
                </div>
                <button
                  onClick={() => setLocalOnly((v) => !v)}
                  className={`relative inline-flex h-5 w-9 items-center rounded-full transition ${
                    localOnly ? 'bg-amber-600' : 'bg-stone-300 dark:bg-stone-700'
                  }`}
                  title="When enabled, answers come strictly from your uploaded documents with no web search"
                >
                  <span
                    className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition ${
                      localOnly ? 'translate-x-4.5' : 'translate-x-1'
                    }`}
                  />
                </button>
              </div>

              <div className="mt-2.5 flex items-center justify-between text-xs text-stone-500 dark:text-stone-400">
                <span>Model</span>
                <select
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                  className="rounded-md border border-stone-200 bg-stone-50 px-2 py-1 text-xs font-medium text-stone-700 outline-none dark:border-stone-700 dark:bg-stone-800 dark:text-stone-200"
                >
                  <option value="ollama" disabled={!systemStatus?.ollama_running}>
                    Ollama (100% Local){!systemStatus?.ollama_running ? ' — offline' : ''}
                  </option>
                  {systemStatus?.gemini_configured && <option value="gemini">Gemini</option>}
                  {systemStatus?.groq_configured && <option value="groq">Groq</option>}
                </select>
              </div>
            </div>

            <button
              onClick={handleClearAllStoredChunks}
              className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-stone-200/90 px-3 py-1.5 text-xs font-medium text-stone-600 transition hover:border-red-300 hover:bg-red-50 hover:text-red-700 dark:border-stone-800 dark:text-stone-400 dark:hover:border-red-900/60 dark:hover:bg-red-950/30 dark:hover:text-red-400"
            >
              <Trash2 size={13} />
              Delete all stored chunks
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="relative flex flex-1 flex-col overflow-hidden">
        {/* Top Bar with Per-Conversation Document Chips */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-stone-200/80 bg-white/75 px-5 py-3 backdrop-blur-md dark:border-stone-800 dark:bg-[#0C0D10]/80">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen((o) => !o)}
              className="rounded-lg p-1.5 text-stone-500 hover:bg-stone-100 dark:text-stone-400 dark:hover:bg-stone-800"
              title="Toggle sidebar"
            >
              <Menu size={18} />
            </button>
            <h1 className="max-w-xs truncate text-sm font-semibold">
              {activeConv?.title || 'New chat'}
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {documents.map((doc) => (
              <span
                key={doc.id}
                className="inline-flex items-center gap-1.5 rounded-full border border-stone-200 bg-stone-50 px-2.5 py-1 text-xs font-medium text-stone-700 dark:border-stone-700 dark:bg-stone-800/80 dark:text-stone-200"
              >
                <FileText size={12} className="text-amber-600 dark:text-amber-400" />
                <span className="max-w-[140px] truncate">{doc.filename}</span>
                <button
                  onClick={() => handleDeleteDoc(doc.id)}
                  className="rounded-full p-0.5 text-stone-400 hover:bg-stone-200 hover:text-stone-700 dark:hover:bg-stone-700 dark:hover:text-white"
                  title="Remove document from this chat"
                >
                  <X size={11} />
                </button>
              </span>
            ))}

            {documents.length > 0 && (
              <button
                onClick={handleClearDocs}
                className="rounded-full px-2.5 py-1 text-xs font-medium text-stone-500 hover:bg-red-50 hover:text-red-600 dark:text-stone-400 dark:hover:bg-red-950/30 dark:hover:text-red-400"
              >
                Clear docs
              </button>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.txt,.md"
              multiple
              className="hidden"
              onChange={(e) => uploadFiles(e.target.files)}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
              className="inline-flex items-center gap-1.5 rounded-full border border-stone-300 bg-white px-3 py-1 text-xs font-medium text-stone-800 shadow-2xs transition hover:bg-stone-50 disabled:opacity-50 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-100 dark:hover:bg-stone-700"
            >
              {isUploading ? <Loader2 size={13} className="animate-spin" /> : <Plus size={13} />}
              Add documents
            </button>
          </div>
        </header>

        {/* Chat Area + Optional Slide-Over Sources Drawer */}
        <div className="flex flex-1 overflow-hidden">
          <div
            className="flex-1 overflow-y-auto px-4 py-6 sm:px-8"
            onDragOver={(e) => {
              e.preventDefault()
              setIsDragging(true)
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setIsDragging(false)
              uploadFiles(e.dataTransfer.files)
            }}
          >
            <div className="mx-auto max-w-3xl">
              {messages.length === 0 ? (
                <div className="mt-10 flex flex-col items-center text-center">
                  <KoraLogo size={48} />
                  <h2 className="mt-4 text-2xl font-semibold tracking-tight">
                    Ask your documents, privately
                  </h2>
                  <p className="mt-1.5 max-w-md text-sm text-stone-500 dark:text-stone-400">
                    Documents you add here stay isolated to this conversation. Start a new chat anytime for a clean slate.
                  </p>

                  {/* Interactive Dropzone */}
                  {documents.length === 0 && (
                    <div
                      onClick={() => fileInputRef.current?.click()}
                      className={`mt-7 flex w-full max-w-lg cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-8 transition ${
                        isDragging
                          ? 'border-amber-500 bg-amber-50/70 dark:bg-amber-950/20'
                          : 'border-stone-300 bg-white hover:border-amber-500/70 hover:bg-stone-50/80 dark:border-stone-700 dark:bg-[#14161C] dark:hover:border-amber-500/60'
                      }`}
                    >
                      <div className="flex h-11 w-11 items-center justify-center rounded-full bg-amber-600/10 text-amber-700 dark:bg-amber-500/15 dark:text-amber-400">
                        {isUploading ? (
                          <Loader2 size={20} className="animate-spin" />
                        ) : (
                          <FolderUp size={20} />
                        )}
                      </div>
                      <p className="mt-3 text-sm font-medium">
                        {isUploading ? 'Processing your documents...' : 'Drop PDF, TXT, or Markdown files here'}
                      </p>
                      <p className="mt-1 text-xs text-stone-400">
                        or click to browse from your computer
                      </p>
                    </div>
                  )}

                  {/* Quick Starter Prompts once docs are attached */}
                  {documents.length > 0 && (
                    <div className="mt-7 flex flex-wrap justify-center gap-2">
                      {STARTER_PROMPTS.map((q) => (
                        <button
                          key={q}
                          onClick={() => handleSend(q)}
                          className="inline-flex items-center gap-1.5 rounded-full border border-stone-200 bg-white px-3.5 py-2 text-xs font-medium text-stone-700 shadow-2xs transition hover:border-amber-500/60 hover:text-amber-700 dark:border-stone-700 dark:bg-stone-800/80 dark:text-stone-200 dark:hover:text-amber-400"
                        >
                          <Sparkles size={12} className="text-amber-600 dark:text-amber-400" />
                          {q}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="space-y-6 pb-4">
                  {messages.map((msg) => {
                    const isUser = msg.role === 'user'
                    const meta = msg.meta || {}
                    const citations = meta.citations || []
                    const trace = meta.trace || []

                    return (
                      <div
                        key={msg.id}
                        className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}
                      >
                        {isUser ? (
                          <div className="max-w-[80%] rounded-2xl rounded-br-sm bg-stone-900 px-4 py-2.5 text-sm leading-relaxed text-white dark:bg-stone-100 dark:text-stone-900">
                            {msg.content}
                          </div>
                        ) : (
                          <div className="w-full space-y-2.5">
                            <div className="prose prose-stone prose-sm max-w-none leading-relaxed dark:prose-invert">
                              <ReactMarkdown>{msg.content}</ReactMarkdown>
                            </div>

                            {/* Minimal Interactive Footer */}
                            <div className="flex flex-wrap items-center gap-2 pt-1">
                              {meta.is_grounded && (
                                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-400">
                                  <ShieldCheck size={12} />
                                  Verified
                                </span>
                              )}

                              {citations.length > 0 && (
                                <button
                                  onClick={() => setActiveCitations(citations)}
                                  className="inline-flex items-center gap-1 rounded-full border border-stone-200 bg-white px-2.5 py-0.5 text-[11px] font-medium text-stone-700 transition hover:border-amber-500/60 hover:text-amber-700 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-200 dark:hover:text-amber-400"
                                >
                                  <BookOpen size={11} />
                                  Sources ({citations.length})
                                </button>
                              )}

                              {trace.length > 0 && (
                                <button
                                  onClick={() =>
                                    setExpandedTraceId(expandedTraceId === msg.id ? null : msg.id)
                                  }
                                  className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] text-stone-400 hover:bg-stone-100 hover:text-stone-600 dark:hover:bg-stone-800 dark:hover:text-stone-300"
                                >
                                  {expandedTraceId === msg.id ? (
                                    <ChevronDown size={12} />
                                  ) : (
                                    <ChevronRight size={12} />
                                  )}
                                  {meta.latency_ms ? `${(meta.latency_ms / 1000).toFixed(1)}s` : 'Steps'}
                                </button>
                              )}
                            </div>

                            {expandedTraceId === msg.id && trace.length > 0 && (
                              <div className="rounded-xl border border-stone-200/80 bg-stone-50 p-3 text-xs text-stone-600 dark:border-stone-800 dark:bg-[#14161C] dark:text-stone-400">
                                <ul className="space-y-1">
                                  {trace.map((step, i) => (
                                    <li key={i} className="flex items-start gap-2">
                                      <CheckCircle2 size={12} className="mt-0.5 flex-shrink-0 text-amber-600" />
                                      <span>{step}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )
                  })}

                  {isSending && (
                    <div className="flex items-center gap-2.5 text-sm text-stone-500 dark:text-stone-400">
                      <Loader2 size={16} className="animate-spin text-amber-600" />
                      <span>Reading your documents and verifying answer...</span>
                    </div>
                  )}
                  <div ref={chatEndRef} />
                </div>
              )}
            </div>
          </div>

          {/* Slide-over Citation Drawer */}
          {activeCitations && (
            <aside className="w-80 flex-shrink-0 overflow-y-auto border-l border-stone-200/80 bg-white p-4 dark:border-stone-800 dark:bg-[#12141A]">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="text-sm font-semibold">Sources</h3>
                <button
                  onClick={() => setActiveCitations(null)}
                  className="rounded-lg p-1 text-stone-400 hover:bg-stone-100 dark:hover:bg-stone-800"
                >
                  <X size={16} />
                </button>
              </div>
              <div className="space-y-3">
                {activeCitations.map((cit) => (
                  <div
                    key={cit.index}
                    className="rounded-xl border border-stone-200/80 bg-stone-50/70 p-3 dark:border-stone-800 dark:bg-[#181B22]"
                  >
                    <div className="flex items-center justify-between text-xs font-medium">
                      <span className="truncate text-amber-700 dark:text-amber-400">
                        [{cit.index}] {cit.source}
                      </span>
                      <span className="ml-2 flex-shrink-0 text-stone-400">p.{cit.page}</span>
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-stone-600 dark:text-stone-300">
                      {cit.excerpt}
                    </p>
                  </div>
                ))}
              </div>
            </aside>
          )}
        </div>

        {/* Bottom Composer */}
        <div className="border-t border-stone-200/70 bg-[#FAFAF9]/90 px-4 py-3.5 backdrop-blur-md dark:border-stone-800 dark:bg-[#0C0D10]/90">
          <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl border border-stone-300/90 bg-white p-2 shadow-xs focus-within:border-amber-600/70 dark:border-stone-700 dark:bg-[#14161C]">
            <button
              onClick={() => fileInputRef.current?.click()}
              className="rounded-xl p-2 text-stone-500 transition hover:bg-stone-100 hover:text-stone-800 dark:text-stone-400 dark:hover:bg-stone-800 dark:hover:text-stone-200"
              title="Attach documents to this chat"
            >
              <Plus size={18} />
            </button>
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  handleSend()
                }
              }}
              placeholder={
                documents.length > 0
                  ? 'Ask a question about your documents...'
                  : 'Upload a document or ask a question...'
              }
              className="max-h-36 flex-1 resize-none bg-transparent py-2 text-sm outline-none placeholder:text-stone-400"
            />
            {isSending ? (
              <button
                onClick={handleStop}
                className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-600 text-white transition hover:bg-amber-700 dark:bg-amber-500 dark:hover:bg-amber-600"
                title="Stop generating"
              >
                <Square size={14} fill="currentColor" />
              </button>
            ) : (
              <button
                onClick={() => handleSend()}
                disabled={!input.trim()}
                className="flex h-9 w-9 items-center justify-center rounded-xl bg-stone-900 text-white transition hover:bg-stone-800 disabled:opacity-35 dark:bg-stone-100 dark:text-stone-900 dark:hover:bg-white"
                title="Send"
              >
                <ArrowUp size={16} />
              </button>
            )}
          </div>
        </div>

        {/* Toast Notification */}
        {toast && (
          <div
            className={`fixed bottom-20 right-6 z-50 rounded-xl px-4 py-2.5 text-xs font-medium shadow-lg ${
              toast.isError
                ? 'bg-red-600 text-white'
                : 'bg-stone-900 text-white dark:bg-stone-100 dark:text-stone-900'
            }`}
          >
            {toast.text}
          </div>
        )}
      </main>
    </div>
  )
}
