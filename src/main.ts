import { createApp } from 'vue'
import { addIcons } from 'ionicons'
import {
  chatbubblesOutline, eyeOutline, micOutline, layersOutline, checkmarkCircle,
} from 'ionicons/icons'

addIcons({
  'chatbubbles-outline': chatbubblesOutline,
  'eye-outline': eyeOutline,
  'mic-outline': micOutline,
  'layers-outline': layersOutline,
  'checkmark-circle': checkmarkCircle,
})
import { IonicVue } from '@ionic/vue'
import App from './App.vue'
import { router } from './router'

import '@ionic/vue/css/core.css'
import '@ionic/vue/css/normalize.css'
import '@ionic/vue/css/structure.css'
import '@ionic/vue/css/typography.css'
import '@ionic/vue/css/padding.css'
import './theme.css'

const app = createApp(App)
app.use(IonicVue)
app.use(router)
router.isReady().then(() => app.mount('#app'))
