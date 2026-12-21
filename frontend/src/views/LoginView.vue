<script setup lang="ts">
import { reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { useAuthStore } from '../stores/auth'

const router = useRouter()
const auth = useAuthStore()

const mode = ref<'login' | 'register'>('login')
const loading = ref(false)

const form = reactive({
  username: '',
  email: '',
  password: '',
})

async function handleSubmit() {
  if (!form.username || !form.password) {
    ElMessage.warning('请输入用户名和密码')
    return
  }

  if (mode.value === 'register' && !form.email) {
    ElMessage.warning('请输入邮箱')
    return
  }

  try {
    loading.value = true

    if (mode.value === 'register') {
      await auth.register(
        form.username,
        form.email,
        form.password,
      )
      ElMessage.success('注册并登录成功')
    } else {
      await auth.login(
        form.username,
        form.password,
      )
      ElMessage.success('登录成功')
    }

    await router.replace('/dashboard')
  } catch (error: any) {
    const detail = error?.response?.data?.detail

    ElMessage.error(
      typeof detail === 'string'
        ? detail
        : '请求失败，请检查账号、密码或后端服务',
    )
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="login-page">
    <div class="login-card">
      <div class="logo">ER</div>

      <h1>Enterprise RAG</h1>
      <p class="subtitle">企业级智能知识库问答系统</p>

      <div class="mode-switch">
        <span
          :class="{ active: mode === 'login' }"
          @click="mode = 'login'"
        >账号登录</span>

        <span
          :class="{ active: mode === 'register' }"
          @click="mode = 'register'"
        >用户注册</span>
      </div>

      <el-form @submit.prevent="handleSubmit">
        <el-form-item>
          <el-input
            v-model="form.username"
            size="large"
            placeholder="请输入用户名"
          />
        </el-form-item>

        <el-form-item v-if="mode === 'register'">
          <el-input
            v-model="form.email"
            size="large"
            placeholder="请输入邮箱"
          />
        </el-form-item>

        <el-form-item>
          <el-input
            v-model="form.password"
            size="large"
            type="password"
            show-password
            placeholder="请输入密码"
            @keyup.enter="handleSubmit"
          />
        </el-form-item>

        <el-button
          type="primary"
          size="large"
          class="login-button"
          :loading="loading"
          @click="handleSubmit"
        >
          {{ mode === 'login' ? '登录系统' : '注册并登录' }}
        </el-button>
      </el-form>

      <p class="footer">
        Enterprise RAG | Intelligent Knowledge Base
      </p>
    </div>
  </div>
</template>

<style scoped>
.login-page {
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #eef3ff, #f7f9fc);
}

.login-card {
  width: 390px;
  padding: 42px;
  background: white;
  border-radius: 16px;
  box-shadow: 0 12px 45px rgba(30, 50, 90, 0.09);
  text-align: center;
}

.logo {
  width: 58px;
  height: 58px;
  margin: 0 auto 20px;
  display: grid;
  place-items: center;
  background: #315efb;
  color: white;
  border-radius: 14px;
  font-size: 22px;
  font-weight: bold;
}

h1 {
  font-size: 25px;
  color: #1e293b;
}

.subtitle {
  color: #94a3b8;
  margin: 12px 0 25px;
}

.mode-switch {
  display: flex;
  justify-content: center;
  gap: 35px;
  margin-bottom: 25px;
  color: #94a3b8;
  cursor: pointer;
}

.mode-switch .active {
  color: #315efb;
  font-weight: bold;
}

.login-button {
  width: 100%;
}

.footer {
  margin-top: 28px;
  font-size: 11px;
  color: #a0a9b8;
}
</style>
