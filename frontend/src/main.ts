import { createApp } from 'vue'
import { createPinia } from 'pinia'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import { UploadFilled, Document } from '@element-plus/icons-vue'
import App from './App.vue'
import router from './router'
import './style.css'

const app = createApp(App)
app.component('UploadFilled', UploadFilled)
app.component('Document', Document)
app.use(createPinia())
app.use(router)
app.use(ElementPlus)

app.mount('#app')
