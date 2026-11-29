import {
  ACESFilmicToneMapping, Color, DirectionalLight, Fog, HalfFloatType, HemisphereLight, PCFSoftShadowMap,
  PMREMGenerator, PointLight, Vector3, WebGLRenderTarget,
} from 'three'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'

const FOG_NEAR = 25
const FOG_FAR = 80
const SHADOW_NEAR = 0.1
const SLOW_FRAME_SECONDS = 1 / 24
const SAMPLE_FRAMES = 90
const MSAA_SAMPLES = 4
const POINT_DECAY = 2

function gpuName(renderer) {
  const gl = renderer.getContext()
  const info = gl.getExtension('WEBGL_debug_renderer_info')
  return info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : ''
}

/** Applies the resolved lighting spec as given: physically-based lights, soft shadows, environment and an AO pass. */
export function createLighting(renderer, scene, camera, spec, onQuality) {
  renderer.toneMapping = ACESFilmicToneMapping
  renderer.toneMappingExposure = spec.exposure
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = PCFSoftShadowMap

  const sky = new Color(spec.sky.background)
  scene.background = sky
  scene.fog = new Fog(sky, FOG_NEAR, FOG_FAR)
  const room = new RoomEnvironment()
  const pmrem = new PMREMGenerator(renderer)
  scene.environment = pmrem.fromScene(room, 0.04).texture
  scene.environmentIntensity = spec.sky.environment_intensity
  room.dispose()
  pmrem.dispose()
  scene.add(new HemisphereLight(spec.sky.hemisphere_sky, spec.sky.hemisphere_ground, spec.sky.hemisphere_intensity))

  const { shadow } = spec
  const sun = new DirectionalLight(spec.sun.color, spec.sun.intensity)
  sun.castShadow = true
  sun.shadow.mapSize.set(shadow.map_size, shadow.map_size)
  Object.assign(sun.shadow.camera, { left: -shadow.radius, right: shadow.radius, top: shadow.radius, bottom: -shadow.radius, near: SHADOW_NEAR, far: shadow.radius * 4 })
  sun.shadow.camera.updateProjectionMatrix()
  sun.shadow.bias = shadow.bias
  sun.shadow.normalBias = shadow.normal_bias
  scene.add(sun, sun.target)
  const towardSun = new Vector3(...spec.sun.direction)

  const roomLights = spec.interior_lights.map((light) => {
    const point = new PointLight(light.color, light.intensity, light.distance, POINT_DECAY)
    scene.add(point)
    return point
  })

  /** One sun and one set of room lights serve every floor; they follow the visible floor's elevation. */
  function setFloorElevation(y) {
    sun.target.position.set(shadow.center[0], shadow.center[1] + y, shadow.center[2])
    sun.position.copy(sun.target.position).addScaledVector(towardSun, shadow.radius * 2)
    sun.target.updateMatrixWorld()
    spec.interior_lights.forEach((light, i) => roomLights[i].position.set(light.position[0], light.position[1] + y, light.position[2]))
  }

  const query = new URLSearchParams(location.search).get('ao')
  let aoOn = spec.ao.enabled
  let reason = ''
  if (query === 'off') { aoOn = false; reason = 'turned off in the address' }
  else if (query !== 'on' && /swiftshader|llvmpipe|software/i.test(gpuName(renderer))) { aoOn = false; reason = 'software rendering' }
  else if (query !== 'on' && matchMedia('(pointer: coarse)').matches) { aoOn = false; reason = 'touch device' }

  let composer = null

  const state = { width: 1, height: 1, frames: 0, total: 0 }
  function ensureComposer() {
    if (composer) return
    const target = new WebGLRenderTarget(state.width, state.height, { type: HalfFloatType, samples: MSAA_SAMPLES })
    composer = new EffectComposer(renderer, target)
    composer.setPixelRatio(renderer.getPixelRatio())
    composer.setSize(state.width, state.height)
    composer.addPass(new RenderPass(scene, camera))
    const ao = new GTAOPass(scene, camera, state.width, state.height)
    ao.output = GTAOPass.OUTPUT.Default
    ao.updateGtaoMaterial({ radius: spec.ao.radius, distanceExponent: 1, thickness: 1, scale: spec.ao.intensity, samples: 16, distanceFallOff: 1, screenSpaceRadius: false })
    ao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 4, radiusExponent: 1, rings: 2, samples: 16 })
    composer.addPass(ao)
    composer.addPass(new OutputPass())
  }

  function announce() { onQuality(aoOn ? '' : `Ambient occlusion off (${reason})`) }
  announce()

  return {
    setFloorElevation,
    resize(width, height) {
      state.width = width
      state.height = height
      composer?.setSize(width, height)
    },
    render(dt) {
      if (aoOn && query !== 'on') {
        state.total += dt
        if (++state.frames >= SAMPLE_FRAMES) {
          if (state.total / state.frames > SLOW_FRAME_SECONDS) { aoOn = false; reason = 'low frame rate'; announce() }
          state.frames = 0
          state.total = 0
        }
      }
      if (aoOn) { ensureComposer(); composer.render(dt) } else renderer.render(scene, camera)
    },
    aoActive: () => aoOn,
  }
}
