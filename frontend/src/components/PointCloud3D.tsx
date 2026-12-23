/**
 * OMNIVIS — 3D point cloud viewer (WebGL via react-three-fiber)
 * Drag to orbit · scroll to zoom · right-drag to pan.
 */
import React, { useEffect, useMemo, useRef } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { useTranslation } from 'react-i18next'
import { useOmnivisStore, PointCloud } from '../store/omnivis.store'

function Cloud({ cloud }: { cloud: PointCloud }) {
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(cloud.positions, 3))
    g.setAttribute('color', new THREE.BufferAttribute(cloud.colors, 3))
    g.computeBoundingSphere()
    return g
  }, [cloud])
  useEffect(() => () => geometry.dispose(), [geometry])
  const size = cloud.method.startsWith('depth') ? 0.07 : 0.05
  return (
    <points geometry={geometry}>
      <pointsMaterial size={size} vertexColors sizeAttenuation transparent opacity={0.95} />
    </points>
  )
}

/** Frames the camera on the cloud the first time it appears and whenever the method changes. */
function AutoFrame({ cloud, controls }: { cloud: PointCloud | null; controls: React.MutableRefObject<any> }) {
  const { camera } = useThree()
  const framedFor = useRef<string | null>(null)
  useEffect(() => {
    if (!cloud || cloud.count === 0 || framedFor.current === cloud.method) return
    framedFor.current = cloud.method
    const box = new THREE.Box3().setFromArray(cloud.positions)
    const sphere = box.getBoundingSphere(new THREE.Sphere())
    const c = sphere.center, r = Math.max(sphere.radius, 0.5)
    // Look from slightly above/right of the original camera viewpoint (origin, facing -Z).
    camera.position.set(c.x + r * 0.6, c.y + r * 0.35, c.z + r * 1.9)
    camera.lookAt(c)
    if (controls.current) {
      controls.current.target.copy(c)
      controls.current.update()
    }
  }, [cloud, camera, controls])
  return null
}

export const PointCloud3D: React.FC<{ compact?: boolean }> = ({ compact }) => {
  const { t } = useTranslation()
  const cloud = useOmnivisStore((s) => s.pointCloud)
  const enabled = useOmnivisStore((s) => s.modules.reconstruction)
  const controls = useRef<any>(null)

  return (
    <div className={`relative w-full ${compact ? 'h-[180px]' : 'h-full'} rounded-lg overflow-hidden bg-[#03050b]`}>
      <Canvas camera={{ fov: 55, near: 0.01, far: 200, position: [2.2, 1.2, 1.5] }} dpr={[1, 2]}
        gl={{ preserveDrawingBuffer: true, antialias: true }}>
        <color attach="background" args={['#03050b']} />
        <gridHelper args={[20, 20, '#1e1b4b', '#0f172a']} position={[0, -2.5, -4]} />
        <axesHelper args={[0.6]} />
        {cloud && cloud.count > 0 && <Cloud cloud={cloud} />}
        <OrbitControls ref={controls} makeDefault enableDamping dampingFactor={0.12} />
        <AutoFrame cloud={cloud} controls={controls} />
      </Canvas>
      <div className="absolute top-2 right-2 text-[10px] font-mono text-white/50 bg-black/50 px-2 py-0.5 rounded">
        {cloud ? `${cloud.count.toLocaleString()} pts · ${cloud.method}` : '0 pts'}
      </div>
      {(!cloud || cloud.count === 0) && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <span className="text-xs text-white/30">{enabled ? t('panel.noPoints') : t('panel.disabled')}</span>
        </div>
      )}
    </div>
  )
}
