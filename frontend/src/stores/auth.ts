import { defineStore } from 'pinia'
import {
  loginApi,
  registerApi,
  getMeApi,
} from '../api/auth'

export const useAuthStore = defineStore('auth', {
  state: () => ({
    token: localStorage.getItem('access_token') || '',
    user: null as Awaited<ReturnType<typeof getMeApi>>['data'] | null,
    initialized: false,
  }),

  getters: {
    isAuthenticated: (state) => !!state.token && !!state.user,
  },

  actions: {
    async login(username: string, password: string) {
      const response = await loginApi({ username, password })

      this.token = response.data.access_token
      localStorage.setItem('access_token', this.token)

      await this.fetchMe()
    },

    async register(
      username: string,
      email: string,
      password: string,
    ) {
      await registerApi({ username, email, password })

      await this.login(username, password)
    },

    async fetchMe() {
      try {
        const response = await getMeApi()
        this.user = response.data
        return response.data
      } catch (error) {
        this.logout()
        throw error
      } finally {
        this.initialized = true
      }
    },

    logout() {
      this.token = ''
      this.user = null
      this.initialized = true
      localStorage.removeItem('access_token')
    },
  },
})
