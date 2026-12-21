
import request from './index'

export interface DocumentItem {
  id: number
  user_id: number
  original_filename: string
  file_extension: string
  content_type: string | null
  file_size: number
  created_at: string
  updated_at: string
}

export interface DocumentListResponse {
  items: DocumentItem[]
  total: number
}

export interface DocumentListParams {
  skip: number
  limit: number
}

// 获取文档列表
export function getDocumentsApi(params: DocumentListParams) {
  return request.get<DocumentListResponse>('/documents/', {
    params,
  })
}

// 上传文档
export function uploadDocumentApi(file: File) {
  const formData = new FormData()
  formData.append('file', file)

  return request.post<DocumentItem>(
    '/documents/upload',
    formData
  )
}

// 获取文档详情
export function getDocumentApi(id: number) {
  return request.get<DocumentItem>(`/documents/${id}`)
}

// 删除文档
export function deleteDocumentApi(id: number) {
  return request.delete(`/documents/${id}`)
}

// 解析文档
export function processDocumentApi(id: number) {
  return request.post(`/documents/${id}/process`)
}
