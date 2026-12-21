
<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getDocumentsApi,
  uploadDocumentApi,
  deleteDocumentApi,
  processDocumentApi,
} from '../api/documents'
import type { DocumentItem } from '../api/documents'

const loading = ref(false)
const uploading = ref(false)

const documents = ref<DocumentItem[]>([])
const total = ref(0)

const page = ref(1)
const pageSize = ref(10)

const keyword = ref('')
const fileInput = ref<HTMLInputElement | null>(null)

const processingIds = ref<number[]>([])

const filteredDocuments = computed(() => {
  const value = keyword.value.trim().toLowerCase()

  if (!value) return documents.value

  return documents.value.filter(item =>
    item.original_filename.toLowerCase().includes(value)
  )
})

// 获取文档列表
async function loadDocuments() {
  loading.value = true

  try {
    const response = await getDocumentsApi({
      skip: (page.value - 1) * pageSize.value,
      limit: pageSize.value,
    })

    documents.value = response.data.items
    total.value = response.data.total
  } catch (error: any) {
    ElMessage.error(
      error.response?.data?.detail || '获取文档列表失败'
    )
  } finally {
    loading.value = false
  }
}

// 选择文件
function selectFiles() {
  fileInput.value?.click()
}

// 上传文件
async function handleFileChange(event: Event) {
  const input = event.target as HTMLInputElement
  const files = Array.from(input.files || [])

  if (!files.length) return

  uploading.value = true

  let successCount = 0
  let failedCount = 0

  try {
    for (const file of files) {
      try {
        await uploadDocumentApi(file)
        successCount++
      } catch {
        failedCount++
      }
    }

    if (successCount > 0) {
      ElMessage.success(`成功上传 ${successCount} 个文件`)
    }

    if (failedCount > 0) {
      ElMessage.warning(`${failedCount} 个文件上传失败`)
    }

    page.value = 1
    await loadDocuments()
  } finally {
    uploading.value = false
    input.value = ''
  }
}

// 解析文档
async function handleProcess(row: DocumentItem) {
  if (processingIds.value.includes(row.id)) return

  processingIds.value.push(row.id)

  try {
    await processDocumentApi(row.id)

    ElMessage.success('文档解析请求已提交')
    await loadDocuments()
  } catch (error: any) {
    ElMessage.error(
      error.response?.data?.detail || '文档解析失败'
    )
  } finally {
    processingIds.value = processingIds.value.filter(
      id => id !== row.id
    )
  }
}

// 删除文档
async function handleDelete(row: DocumentItem) {
  try {
    await ElMessageBox.confirm(
      `确定删除文档「${row.original_filename}」吗？`,
      '删除确认',
      {
        confirmButtonText: '确认删除',
        cancelButtonText: '取消',
        type: 'warning',
      }
    )

    await deleteDocumentApi(row.id)

    ElMessage.success('文档已删除')

    if (documents.value.length === 1 && page.value > 1) {
      page.value--
    }

    await loadDocuments()
  } catch (error: any) {
    if (error !== 'cancel' && error !== 'close') {
      ElMessage.error(
        error.response?.data?.detail || '删除失败'
      )
    }
  }
}

// 分页
function handlePageChange(value: number) {
  page.value = value
  loadDocuments()
}

function handleSizeChange(value: number) {
  pageSize.value = value
  page.value = 1
  loadDocuments()
}

// 文件大小格式化
function formatSize(size: number) {
  if (size < 1024) return `${size} B`
  if (size < 1024 * 1024) {
    return `${(size / 1024).toFixed(2)} KB`
  }

  return `${(size / 1024 / 1024).toFixed(2)} MB`
}

// 时间格式化
function formatDate(value: string) {
  return new Date(value).toLocaleString('zh-CN')
}

onMounted(loadDocuments)
</script>

<template>
  <div class="documents-page">

    <header class="page-header">
      <div>
        <h2>知识库管理</h2>
        <p>管理企业知识库中的文档资源</p>
      </div>

      <div class="header-actions">
        <el-button @click="loadDocuments" :loading="loading">
          刷新
        </el-button>

        <el-button
          type="primary"
          :loading="uploading"
          @click="selectFiles"
        >
          上传文档
        </el-button>

        <input
          ref="fileInput"
          type="file"
          multiple
          hidden
          @change="handleFileChange"
        />
      </div>
    </header>

    <div class="statistics">
      <div class="stat-card">
        <span>文档总数</span>
        <strong>{{ total }}</strong>
      </div>

      <div class="stat-card">
        <span>当前页文档</span>
        <strong>{{ documents.length }}</strong>
      </div>

      <div class="stat-card">
        <span>当前页码</span>
        <strong>{{ page }}</strong>
      </div>
    </div>

    <section class="document-panel">

      <div class="panel-header">
        <div>
          <h3>文档列表</h3>
          <p>管理、上传和解析知识库文档</p>
        </div>

        <el-input
          v-model="keyword"
          placeholder="搜索当前页文件名称"
          clearable
          style="width: 260px"
        />
      </div>

      <el-table
        v-loading="loading"
        :data="filteredDocuments"
        stripe
        style="width: 100%"
        empty-text="暂无文档，请上传文件"
      >
        <el-table-column
          prop="original_filename"
          label="文件名称"
          min-width="220"
          show-overflow-tooltip
        />

        <el-table-column
          prop="file_extension"
          label="文件类型"
          width="110"
        >
          <template #default="{ row }">
            <el-tag type="info">
              {{ row.file_extension || '未知' }}
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column
          label="文件大小"
          width="130"
        >
          <template #default="{ row }">
            {{ formatSize(row.file_size) }}
          </template>
        </el-table-column>

        <el-table-column
          label="上传时间"
          min-width="190"
        >
          <template #default="{ row }">
            {{ formatDate(row.created_at) }}
          </template>
        </el-table-column>

        <el-table-column
          label="更新时间"
          min-width="190"
        >
          <template #default="{ row }">
            {{ formatDate(row.updated_at) }}
          </template>
        </el-table-column>

        <el-table-column
          label="操作"
          width="190"
          fixed="right"
        >
          <template #default="{ row }">
            <el-button
              type="primary"
              link
              :loading="processingIds.includes(row.id)"
              @click="handleProcess(row)"
            >
              解析
            </el-button>

            <el-button
              type="danger"
              link
              @click="handleDelete(row)"
            >
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <div class="pagination">
        <el-pagination
          v-model:current-page="page"
          v-model:page-size="pageSize"
          :total="total"
          :page-sizes="[10, 20, 50, 100]"
          layout="total, sizes, prev, pager, next, jumper"
          @current-change="handlePageChange"
          @size-change="handleSizeChange"
        />
      </div>

    </section>

  </div>
</template>

<style scoped>
.documents-page {
  min-height: 100vh;
  padding: 30px;
  background: #f5f7fb;
}

.page-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 28px;
}

.page-header h2 {
  font-size: 25px;
  color: #1e293b;
  margin: 0;
}

.page-header p {
  color: #94a3b8;
  margin-top: 10px;
}

.header-actions {
  display: flex;
  gap: 12px;
}

.statistics {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 20px;
  margin-bottom: 25px;
}

.stat-card {
  background: white;
  padding: 25px;
  border-radius: 12px;
}

.stat-card span {
  display: block;
  color: #94a3b8;
  margin-bottom: 15px;
}

.stat-card strong {
  font-size: 28px;
  color: #1e293b;
}

.document-panel {
  background: white;
  border-radius: 12px;
  padding: 25px;
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 25px;
}

.panel-header h3 {
  font-size: 18px;
  color: #1e293b;
  margin: 0;
}

.panel-header p {
  font-size: 13px;
  color: #94a3b8;
  margin-top: 8px;
}

.pagination {
  display: flex;
  justify-content: flex-end;
  margin-top: 25px;
}

@media (max-width: 768px) {
  .documents-page {
    padding: 15px;
  }

  .page-header,
  .panel-header {
    align-items: flex-start;
    flex-direction: column;
    gap: 15px;
  }

  .statistics {
    grid-template-columns: 1fr;
  }

  .pagination {
    overflow-x: auto;
  }
}
</style>
