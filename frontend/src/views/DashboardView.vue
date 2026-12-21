
<script setup lang="ts">
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { useAuthStore } from '../stores/auth'

const router = useRouter()
const auth = useAuthStore()

async function logout() {
  auth.logout()
  ElMessage.success('已退出登录')
  await router.replace('/login')
}
</script>

<template>
  <div class="dashboard">
    <aside class="sidebar">
  <div class="brand">Enterprise RAG</div>

  <router-link to="/dashboard" class="menu" active-class="active">
    工作台
  </router-link>

  <router-link to="/documents" class="menu" active-class="active">
    文档管理
  </router-link>

  <router-link to="/chat" class="menu" active-class="active">
    智能问答
  </router-link>
</aside>

    <main class="main">
      <header class="header">
        <div>
          <h2>工作台</h2>
          <p>欢迎回来，{{ auth.user?.username }}</p>
        </div>

        <el-button type="danger" plain @click="logout">
          退出登录
        </el-button>
      </header>

      <section class="welcome">
        <h1>企业知识库管理平台</h1>
        <p>
          欢迎使用 Enterprise RAG 智能知识库系统
        </p>
      </section>

      <section class="statistics">
        <div class="stat-card">
          <span>知识库文档</span>
          <strong>0</strong>
        </div>

        <div class="stat-card">
          <span>知识库分块</span>
          <strong>0</strong>
        </div>

        <div class="stat-card">
          <span>问答次数</span>
          <strong>0</strong>
        </div>

        <div class="stat-card">
          <span>系统状态</span>
          <strong class="online">运行中</strong>
        </div>
      </section>

      <section class="content-card">
        <h3>系统功能</h3>
        <p>
          文档管理、混合检索、Reranker 重排序、
          RAG 智能问答。
        </p>
      </section>
    </main>
  </div>
</template>

<style scoped>
.dashboard {
  display: flex;
  min-height: 100vh;
  background: #f5f7fb;
}

.sidebar {
  width: 230px;
  flex-shrink: 0;
  background: #17233c;
  color: white;
  padding: 28px 16px;
}

.brand {
  font-size: 20px;
  font-weight: bold;
  padding: 10px;
  margin-bottom: 35px;
}

.menu {
  padding: 15px;
  margin-bottom: 8px;
  color: #bdc8db;
  border-radius: 8px;
  cursor: pointer;
}

.menu {
  display: block;
  text-decoration: none;
  cursor: pointer;
}
.menu.active {
  background: #315efb;
  color: white;
}

.main {
  flex: 1;
  min-width: 0;
  padding: 30px;
}

.header {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.header p {
  color: #94a3b8;
}

.welcome {
  margin: 30px 0;
  padding: 30px;
  background: white;
  border-radius: 12px;
}

.welcome p {
  color: #94a3b8;
}

.statistics {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 20px;
}

.stat-card {
  padding: 25px;
  background: white;
  border-radius: 12px;
}

.stat-card span {
  display: block;
  color: #94a3b8;
  margin-bottom: 18px;
}

.stat-card strong {
  font-size: 28px;
}

.stat-card .online {
  color: #16a34a;
  font-size: 20px;
}

.content-card {
  background: white;
  margin-top: 25px;
  padding: 25px;
  border-radius: 12px;
}

.content-card p {
  color: #64748b;
}

@media (max-width: 900px) {
  .statistics {
    grid-template-columns: repeat(2, 1fr);
  }
}
</style>
