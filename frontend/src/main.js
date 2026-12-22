import { createApp, h } from 'vue'
import { createRouter, createWebHashHistory, RouterView } from 'vue-router'
import 'frappe-ui/style.css'
import './style.css'
import App from './App.vue'

const pages = ['playground', 'performance', 'scheduler', 'architecture', 'documentation', 'history', 'metrics']
const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    ...pages.map(name => ({ name, path: '/' + name, component: App })),
    { path: '/:pathMatch(.*)*', redirect: { name: 'playground' } },
  ],
})
const app = createApp({ render: () => h(RouterView) }).use(router)
router.isReady().then(() => app.mount('#app'))
