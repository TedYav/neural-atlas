import { cell, into, units, virtualChild, weights, type Path, type Region } from './atlas.ts'
import type { Lens } from './navigate.ts'
import type { Layout } from './draw/details.ts'
import type { Angles } from './orbit.ts'
import { palettes } from './draw/color.ts'
import { gpt, type Model } from './models.ts'

export const leaf = (node: Region) => node.address.split(':').at(-1)!

/** Human addresses are one-based. A module marker A/F identifies the whole
 * half. Its children use distinct typed slots under the common block, e.g.
 * 47:04:E:83:227, 47:H004:Q:83:227 and 47:KV04:V:83:227. */
export function locate(lens: Lens, address: string): Path | undefined {
  if (address.length > 80 || !/^[A-Za-z0-9]+(:[A-Za-z0-9]+)*$/.test(address)) return
  const [top] = address.split(':')
  const plate = top === 'IN' ? 0 : top === 'OUT' ? lens.model.layers + 1 : Number(top)
  if (!Number.isInteger(plate) || plate < 0 || plate > lens.model.layers + 1) return
  const matches = (r: Region) => address === r.address || address.startsWith(r.address + ':')
  let r = lens.plate(plate)
  if (!matches(r)) return
  const path = [r]
  while (r.address !== address) {
    if (r.role === 'matrix' || r.role === 'unit') {
      const part = address.slice(r.address.length + 1).split(':')[0]
      const g = r.role === 'matrix' ? units(r) : weights(r)
      const index = part === 'b' && r.role === 'unit' && r.tensor?.bias ? g.count - 1 : Number(part) - 1
      if (!Number.isInteger(index) || index < 0 || index >= g.count) return
      r = virtualChild(r, index, cell(g, index))
      if (!matches(r)) return
    } else {
      const child =
        r.children.find(matches) ??
        (r.role === 'layer' ? r.children.find((k) => k.children.some(matches)) : undefined)
      if (!child) return
      r = child
    }
    path.push(r)
  }
  return path
}

export function aim(lens: Lens, address: string) {
  const path = locate(lens, address)
  if (!path) return false
  const target = path.at(-1)!
  lens.select([...path.slice(0, -1), ...into(target)])
  const stop = lens.stops.find((s) => s.node?.address === address)
  if (!stop) return false
  lens.cam = stop.cam
  return true
}

// These options live inside the fragment with the model address. Preserve the
// original URLs for the default view. Never put prompts or edited weights here.
export interface Appearance {
  layout: Layout
  skin: number
  orbit?: Angles
  spinning?: boolean
}

const degree = Math.PI / 180
export function placeHash(model: Model, address: string | undefined, appearance: Appearance) {
  const options: string[] = []
  const { layout, skin, orbit, spinning } = appearance
  if (layout !== 'sheets') options.push('view=' + layout)
  if (skin !== 0) options.push('palette=' + palettes[skin].name.toLowerCase())
  if (orbit)
    options.push(
      'orbit=' +
        (spinning ? 'spin' : Math.round(orbit.yaw / degree) + ',' + Math.round(orbit.pitch / degree)),
    )
  const path = address ? '/' + address : ''
  const suffix = options.length ? '?' + options.join('&') : ''
  return model === gpt && !path && !suffix ? '' : '#' + model.id + path + suffix
}

export function appearanceOf(query: string): Appearance {
  const params = new URLSearchParams(query)
  const layout = params.get('view')
  const palette = params.get('palette')
  const result: Appearance = {
    layout: layout === 'starfield' || layout === 'stars' ? layout : 'sheets',
    skin: Math.max(
      0,
      palettes.findIndex((p) => p.name.toLowerCase() === palette),
    ),
  }
  const rotation = params.get('orbit')
  if (rotation === 'spin') result.spinning = true
  else if (rotation && /^-?\d{1,3},-?\d{1,2}$/.test(rotation)) {
    const [yaw, pitch] = rotation.split(',').map(Number)
    if (Math.abs(yaw) <= 180 && Math.abs(pitch) <= 84)
      result.orbit = { yaw: yaw * degree, pitch: pitch * degree }
  }
  return result
}
