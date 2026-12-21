import request from './index'

export interface UserInfo {
  id: number
  username: string
  email: string
  is_active: boolean
  created_at: string
  updated_at: string
}

export interface LoginResponse {
  access_token: string
  token_type: string
}

export function loginApi(data: {
  username: string
  password: string
}) {
  return request.post<LoginResponse>('/users/login', data)
}

export function registerApi(data: {
  username: string
  email: string
  password: string
}) {
  return request.post<UserInfo>('/users/register', data)
}

export function getMeApi() {
  return request.get<UserInfo>('/users/me')
}
