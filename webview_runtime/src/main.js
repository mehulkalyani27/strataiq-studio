import {
  DoubleSide, Group, MathUtils, Mesh, MeshBasicMaterial, PerspectiveCamera, Raycaster, Scene, Vector2, Vector3,
  WebGLRenderer,
} from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { createLighting } from './lighting.js'

const EYE_HEIGHT = 1.65
const RADIUS = 0.25
const WALK_SPEED = 1.7
const KEY_SPEED = 2.2
const LOOK_SPEED = 0.0042
const DRAG_THRESHOLD = 6
const FLY_SECONDS = 1.1
const GLASS_OPACITY = 0.28
const SHADOWED = ['wall_', 'floor_', 'ceiling_', 'furn_']

const data = JSON.parse(document.getElementById('strataiq-data').textContent)
const { manifest, config, floors, lighting: lightingSpec } = data
const $ = (id) => document.getElementById(id)
const say = (type, detail = {}) => {
  try { window.parent.postMessage({ source: 'strataiq', type, ...detail }, '*') } catch { /* standalone */ }
}
const el = (tag, className, text) => {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

const renderer = new WebGLRenderer({ antialias: true, canvas: $('view') })
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
const scene = new Scene()
const camera = new PerspectiveCamera(70, 1, 0.05, 200)
camera.rotation.order = 'YXZ'

const state = {
  floor: manifest.spawn.floor ?? floors[0]?.id, yaw: manifest.spawn.yaw, pitch: 0,
  pos: new Vector3(manifest.spawn.x, 0, manifest.spawn.z), target: null, fly: null, keys: new Set(),
}
const lighting = createLighting(renderer, scene, camera, lightingSpec, (text) => {
  const note = $('quality')
  note.textContent = text
  note.hidden = text === ''
})
const floorGroups = new Map()
const pickables = []
let hoverUnit = null

function floorOf(id) { return floors.find((f) => f.id === id) ?? floors[0] }
function elevationOf(id) { return floorOf(id).elevation_m }

function resize() {
  const { clientWidth: w, clientHeight: h } = document.body
  renderer.setSize(w, h, false)
  lighting.resize(w, h)
  camera.aspect = w / h
  camera.updateProjectionMatrix()
}
window.addEventListener('resize', resize)

function pushOut(p) {
  const { bounds: b, colliders } = floorOf(state.floor)
  p.x = MathUtils.clamp(p.x, b.min_x + RADIUS, b.max_x - RADIUS)
  p.z = MathUtils.clamp(p.z, b.min_z + RADIUS, b.max_z - RADIUS)
  for (const wall of colliders) {
    const dx = wall.x1 - wall.x0, dz = wall.z1 - wall.z0
    const lenSq = dx * dx + dz * dz
    if (lenSq === 0) continue
    const t = MathUtils.clamp(((p.x - wall.x0) * dx + (p.z - wall.z0) * dz) / lenSq, 0, 1)
    const cx = wall.x0 + t * dx, cz = wall.z0 + t * dz
    const ox = p.x - cx, oz = p.z - cz
    const dist = Math.hypot(ox, oz)
    const min = RADIUS + wall.t / 2
    if (dist < min) {
      const nx = dist > 1e-6 ? ox / dist : -dz / Math.sqrt(lenSq)
      const nz = dist > 1e-6 ? oz / dist : dx / Math.sqrt(lenSq)
      p.x = cx + nx * min
      p.z = cz + nz * min
    }
  }
}

function step(dx, dz) {
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dz) / 0.08))
  for (let i = 0; i < steps; i++) {
    state.pos.x += dx / steps
    state.pos.z += dz / steps
    pushOut(state.pos)
  }
}

function applyCamera() {
  camera.position.set(state.pos.x, elevationOf(state.floor) + EYE_HEIGHT, state.pos.z)
  camera.rotation.set(state.pitch, state.yaw, 0)
}

function setFloor(id) {
  if (!floorGroups.has(id)) return
  state.floor = id
  lighting.setFloorElevation(elevationOf(id))
  for (const [key, group] of floorGroups) group.visible = key === id
  for (const button of document.querySelectorAll('[data-floor]')) {
    button.setAttribute('aria-pressed', String(button.dataset.floor === id))
  }
  say('floor-changed', { floor: id })
}

function teleport(stop) {
  if (stop.floor && stop.floor !== state.floor) setFloor(stop.floor)
  state.target = null
  state.fly = { from: state.pos.clone(), fromYaw: state.yaw, toYaw: stop.yaw, to: new Vector3(stop.x, 0, stop.z), t: 0 }
  const note = $('note')
  note.textContent = [stop.label, stop.narration].filter(Boolean).join(' - ')
  note.hidden = false
  say('tour-stop', { id: stop.id })
}

function wrapAngle(a) { return Math.atan2(Math.sin(a), Math.cos(a)) }

function update(dt) {
  if (state.fly) {
    state.fly.t = Math.min(1, state.fly.t + dt / FLY_SECONDS)
    const e = state.fly.t * state.fly.t * (3 - 2 * state.fly.t)
    state.pos.lerpVectors(state.fly.from, state.fly.to, e)
    state.yaw = state.fly.fromYaw + wrapAngle(state.fly.toYaw - state.fly.fromYaw) * e
    if (state.fly.t >= 1) state.fly = null
  }
  const forward = (state.keys.has('KeyW') || state.keys.has('ArrowUp') ? 1 : 0) - (state.keys.has('KeyS') || state.keys.has('ArrowDown') ? 1 : 0)
  const strafe = (state.keys.has('KeyD') ? 1 : 0) - (state.keys.has('KeyA') ? 1 : 0)
  const turn = (state.keys.has('ArrowLeft') ? 1 : 0) - (state.keys.has('ArrowRight') ? 1 : 0)
  if (turn) state.yaw += turn * 1.8 * dt
  if (forward || strafe) {
    state.target = null
    state.fly = null
    const sin = Math.sin(state.yaw), cos = Math.cos(state.yaw)
    step((-sin * forward + cos * strafe) * KEY_SPEED * dt, (-cos * forward - sin * strafe) * KEY_SPEED * dt)
  } else if (state.target) {
    const dx = state.target.x - state.pos.x, dz = state.target.z - state.pos.z
    const dist = Math.hypot(dx, dz)
    if (dist < 0.06) state.target = null
    else {
      const move = Math.min(dist, WALK_SPEED * dt)
      const before = state.pos.clone()
      step((dx / dist) * move, (dz / dist) * move)
      if (before.distanceTo(state.pos) < move * 0.15) state.target = null
    }
  }
  applyCamera()
}

const raycaster = new Raycaster()
const ndc = new Vector2()
function pick(clientX, clientY, objects) {
  const rect = renderer.domElement.getBoundingClientRect()
  ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1)
  raycaster.setFromCamera(ndc, camera)
  return raycaster.intersectObjects(objects, false)[0]
}

function showCard(hotspot, code) {
  const card = $('card')
  card.replaceChildren(el('strong', '', hotspot.title), el('span', 'code', code ?? hotspot.local_id), el('p', '', hotspot.blurb))
  card.style.borderColor = hotspot.accent_hex
  card.hidden = false
  say('unit-selected', { local_id: hotspot.local_id, code })
}

let down = null
const canvas = renderer.domElement
canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, moved: false, id: e.pointerId }; canvas.setPointerCapture(e.pointerId) })
canvas.addEventListener('pointermove', (e) => {
  if (down && e.pointerId === down.id) {
    const dx = e.clientX - down.x, dy = e.clientY - down.y
    if (down.moved || Math.hypot(dx, dy) > DRAG_THRESHOLD) {
      down.moved = true
      state.yaw -= (e.movementX ?? dx) * LOOK_SPEED
      state.pitch = MathUtils.clamp(state.pitch - (e.movementY ?? dy) * LOOK_SPEED, -1.2, 1.2)
      down.x = e.clientX
      down.y = e.clientY
    }
    return
  }
  const hit = pick(e.clientX, e.clientY, pickables.filter((m) => m.parent?.visible))
  const id = hit?.object.userData.localId ?? null
  if (id !== hoverUnit) {
    hoverUnit = id
    canvas.style.cursor = id ? 'pointer' : 'crosshair'
  }
})
canvas.addEventListener('pointerup', (e) => {
  const wasDrag = down?.moved
  down = null
  if (wasDrag) return
  const group = floorGroups.get(state.floor)
  const unit = pick(e.clientX, e.clientY, pickables.filter((m) => m.parent === group))
  const floorHit = pick(e.clientX, e.clientY, group.userData.floors)
  if (unit && (!floorHit || unit.distance <= floorHit.distance + 0.05)) {
    const hotspot = config.unit_hotspots.find((h) => h.local_id === unit.object.userData.localId)
    if (hotspot) {
      showCard(hotspot, (data.unit_codes[hotspot.local_id] ?? {})[state.floor])
      return
    }
  }
  if (floorHit) {
    state.fly = null
    state.target = { x: floorHit.point.x, z: floorHit.point.z }
  }
})
window.addEventListener('keydown', (e) => { if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) { state.keys.add(e.code); e.preventDefault() } })
window.addEventListener('keyup', (e) => state.keys.delete(e.code))
window.addEventListener('blur', () => state.keys.clear())

function buildUi() {
  const welcome = $('welcome')
  welcome.replaceChildren(el('h1', '', config.welcome.title), el('h2', '', config.welcome.subtitle), el('p', '', config.welcome.body))
  const start = el('button', 'primary', 'Start walking')
  start.addEventListener('click', () => { welcome.hidden = true })
  welcome.append(start)
  const tour = $('tour')
  for (const stop of data.tour) {
    const pill = el('button', 'pill', stop.label)
    pill.dataset.stop = stop.id
    pill.addEventListener('click', () => teleport(stop))
    tour.append(pill)
  }
  const units = $('units')
  for (const hotspot of config.unit_hotspots) {
    const chip = el('button', 'pill', hotspot.title)
    chip.addEventListener('click', () => showCard(hotspot, (data.unit_codes[hotspot.local_id] ?? {})[state.floor]))
    units.append(chip)
  }
  const switcher = $('floors')
  for (const floor of floors) {
    const button = el('button', 'pill', floor.label)
    button.dataset.floor = floor.id
    button.addEventListener('click', () => setFloor(floor.id))
    switcher.append(button)
  }
  switcher.hidden = floors.length < 2
  $('help').textContent = 'Click the floor to walk - WASD / arrows to move - drag to look'
}

function decode(base64) {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return bytes.buffer
}

new GLTFLoader().parse(decode(data.glb_base64), '', (gltf) => {
  const accents = new Map(config.unit_hotspots.map((h) => [h.local_id, h.accent_hex]))
  for (const floor of floors) {
    const storey = gltf.scene.getObjectByName(floor.node)
    if (!storey) throw new Error(`the model has no node ${floor.node}`)
    const group = new Group()
    group.add(storey)
    group.userData.floors = []
    storey.traverse((node) => {
      if (!(node instanceof Mesh)) return
      const name = node.name
      if (name.startsWith('pick_')) {
        const localId = name.slice(5)
        node.userData.localId = localId
        node.material = new MeshBasicMaterial({ color: accents.get(localId) ?? '#9c7a3a', transparent: true, opacity: 0.18, depthWrite: false, side: DoubleSide })
        node.visible = false
        pickables.push(node)
        return
      }
      if (name.startsWith('glass_')) {
        Object.assign(node.material, { transparent: true, opacity: GLASS_OPACITY, depthWrite: false, roughness: 0.05 })
      } else if (SHADOWED.some((prefix) => name.startsWith(prefix))) {
        node.castShadow = true
        node.receiveShadow = true
      }
      if (name.startsWith('floor_')) group.userData.floors.push(node)
    })
    scene.add(group)
    floorGroups.set(floor.id, group)
  }
  buildUi()
  setFloor(state.floor)
  resize()
  document.body.dataset.ready = 'true'
  say('ready', { floors: floors.length })
}, (error) => {
  $('help').textContent = 'The model could not be loaded'
  document.body.dataset.error = String(error?.message ?? error)
})

let last = performance.now()
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.1, (now - last) / 1000)
  last = now
  update(dt)
  for (const m of pickables) m.visible = m.userData.localId === hoverUnit
  lighting.render(dt)
})

window.StrataIQ = {
  teleport: (id) => { const stop = data.tour.find((s) => s.id === id); if (stop) teleport(stop); return Boolean(stop) },
  setFloor,
  state: () => ({ x: state.pos.x, z: state.pos.z, yaw: state.yaw, floor: state.floor, walking: Boolean(state.target || state.fly) }),
  walkTo: (x, z) => { state.fly = null; state.target = { x, z } },
  tourIds: () => data.tour.map((s) => s.id),
}

window.addEventListener('message', (event) => {
  const message = event.data
  if (event.source !== window.parent || !message || message.source !== 'strataiq-host') return
  if (message.type === 'set-floor' && typeof message.floor === 'string') setFloor(message.floor)
  if (message.type === 'teleport' && typeof message.id === 'string') window.StrataIQ.teleport(message.id)
})
