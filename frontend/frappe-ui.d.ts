// Frappe UI ships its entire source tree as the root type entry.
// Check our component contracts against the same source exports used at runtime.
export { Button } from './node_modules/frappe-ui/src/components/Button'
export { Badge } from './node_modules/frappe-ui/src/components/Badge'
export { Select } from './node_modules/frappe-ui/src/components/Select'
export { Tooltip } from './node_modules/frappe-ui/src/components/Tooltip'
// Use the published Dropdown contract without compiling its internal router menu.
import type { FunctionalComponent } from 'vue'
import type { DropdownProps, DropdownEmits, DropdownSlots } from './node_modules/frappe-ui/src/components/Dropdown/types'
export const Dropdown: FunctionalComponent<DropdownProps, DropdownEmits, DropdownSlots>
export { useColorScheme } from './node_modules/frappe-ui/src/composables/useColorScheme'
