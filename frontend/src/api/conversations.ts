import request from './index'

export interface ConversationItem {
  id: number
  user_id: number
  title: string
  created_at: string
  updated_at: string
}

export interface ConversationListResponse {
  items: ConversationItem[]
  total: number
}

export interface ConversationMessage {
  id: number
  conversation_id: number
  role: 'user' | 'assistant'
  content: string
  sources: Array<Record<string, unknown>>
  model: string | null
  token_usage: Record<string, unknown> | null
  created_at: string
}

export interface ConversationDetail extends ConversationItem {
  messages: ConversationMessage[]
}

export function getConversationsApi(params: { skip?: number; limit?: number } = {}) {
  return request.get<ConversationListResponse>('/conversations/', {
    params: {
      skip: params.skip ?? 0,
      limit: params.limit ?? 50,
    },
  })
}

export function createConversationApi(data: { title: string }) {
  return request.post<ConversationItem>('/conversations/', data)
}

export function getConversationApi(id: number) {
  return request.get<ConversationDetail>(`/conversations/${id}`)
}

export function updateConversationApi(id: number, data: { title: string }) {
  return request.patch<ConversationItem>(`/conversations/${id}`, data)
}

export function deleteConversationApi(id: number) {
  return request.delete(`/conversations/${id}`)
}