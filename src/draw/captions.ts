import type { Region } from '../atlas.ts'
import { leaf } from '../location.ts'
import { amount, clamp, full, type Rect } from '../math.ts'
import { blockAt, type Model } from '../models.ts'
import { blend, colorAt, ink, tint, type RGB } from './color.ts'
import type { Pen } from './pens.ts'

/** The surrounding color belongs to the block. The two panel accents
 * distinguish jobs, without losing the block's color as we go deeper. */
export function panelColor(depth: RGB, skin: number, feed: boolean) {
  return blend(depth, colorAt(skin, feed ? 0.78 : 0.11), 0.58)
}
const accents: Record<string, number> = {
  query: 0,
  key: 0.33,
  value: 0.62,
  mix: 0.2,
  up: 0.2,
  gate: 1,
  down: 0.68,
  route: 0.9,
}
export function matrixColor(c: RGB, n: Region, skin: number) {
  const target = accents[n.tensor!.kind]
  return target === undefined ? c : blend(c, colorAt(skin, target), 0.72)
}
export const share = (n: number, total: number) => {
  const percent = (100 * n) / total
  if (percent > 0 && percent < 0.1) return Number(percent.toPrecision(2)) + '%'
  return Number(percent.toFixed(percent < 1 || percent > 99 ? 2 : 1)) + '%'
}

/** Give counts priority over secondary dimensions, adapting to what fits.
 * When there is only space for an index, its parent shows the shared size. */
function label(
  ctx: Pen,
  r: Rect,
  tone: RGB,
  names: string[],
  metrics: string[],
  size: number,
  mid: number,
  halo = false,
) {
  if (size < 8 || r.w < 18 || r.h < 11) return
  const pad = clamp(r.w * 0.036, r.w < 90 ? 2 : 4, 24)
  const gap = r.w < 90 ? 3 : 8
  const width = r.w - 2 * pad
  const small = clamp(size - 1.2, 8, 14)
  const font = `540 ${size}px Inter, sans-serif`
  const mono = `400 ${small}px "Plex Mono", monospace`
  ctx.font = font
  let title = ''
  let metric = ''
  for (const name of names) {
    const left = ctx.measureText(name).width
    if (left > width) continue
    if (!title) title = name
    const fit = metrics.find((t) => t.length * small * 0.6 + left + gap < width)
    if (fit) {
      title = name
      metric = fit
      break
    }
  }
  if (!title) return
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillStyle = ink(tint(tone, 0.76))
  if (halo) {
    ctx.lineWidth = 3
    ctx.lineJoin = 'round'
    ctx.strokeStyle = '#090d1de6'
    ctx.strokeText(title, r.x + pad, mid)
  }
  ctx.fillText(title, r.x + pad, mid)
  if (metric) {
    ctx.font = mono
    ctx.fillStyle = ink(tint(tone, 0.39))
    ctx.textAlign = 'right'
    if (halo) ctx.strokeText(metric, r.x + r.w - pad, mid)
    ctx.fillText(metric, r.x + r.w - pad, mid)
  }
}

/** Width is literal parameter share. The soft fans below explain why the
 * two panels are expanded to useful interactive sizes in the diagram. */
export function sheetCaption(ctx: Pen, r: Rect, node: Region, c: RGB, skin: number, stars = false) {
  const layer = node.role === 'layer'
  if (r.h < 140 || r.w < 80) return
  const text =
    node.role === 'output' && node.children.some((n) => n.tensor?.shared)
      ? ' unique parameters'
      : ' parameters'
  const size = clamp(Math.min(r.h * 0.044, r.w * 0.05), 10, 17)
  const left = r.x + r.w * 0.025
  const right = r.x + r.w * 0.975
  const row = { ...r, x: left, w: right - left }
  label(
    ctx,
    r,
    c,
    [node.title, leaf(node)],
    [full(node.count) + text, amount(node.count) + text, amount(node.count)],
    size,
    r.y + r.h * (layer ? 0.04 : 0.056),
  )
  if (!layer || r.h < 175) return
  const [a, f] = node.children
  const split = left + (row.w * a.count) / node.count
  const y = r.y + r.h * 0.074
  const height = clamp(r.h * 0.012, 3, 10)
  const end = r.y + a.box.y * r.h
  for (const [i, n] of [a, f].entries()) {
    const start = i ? split : left,
      finish = i ? right : split
    const tone = panelColor(c, skin, i === 1)
    ctx.fillStyle = ink(tone, 0.91)
    ctx.fillRect(start, y, finish - start, height)
    if (stars) continue
    const dy = y + height
    const fade = ctx.createLinearGradient(0, dy, 0, end)
    fade.addColorStop(0, ink(tone, 0.3))
    fade.addColorStop(1, ink(tone, 0.032))
    ctx.fillStyle = fade
    ctx.beginPath()
    ctx.moveTo(start, dy)
    ctx.lineTo(finish, dy)
    ctx.lineTo(r.x + (n.box.x + n.box.w) * r.w, end)
    ctx.lineTo(r.x + n.box.x * r.w, end)
    ctx.closePath()
    ctx.fill()
  }
  ctx.fillStyle = '#f7fcff'
  ctx.fillRect(split - 0.5, y - 1, 1, height + 2)
}

export function groupCaption(ctx: Pen, r: Rect, node: Region, c: RGB, m: Model) {
  const { role, title } = node
  const mod = role === 'attention' || role === 'feed'
  const band = r.h * (mod ? 0.104 : node.address === 'IN:IMG' ? 0.11 : 0.235)
  if (r.w < 22 || band < 9) return
  const size = clamp(Math.min(r.w * 0.075, band * 0.64), 9, mod ? 15 : 16)
  const count = amount(node.count)
  const mid = r.y + band * 0.5
  if (mod) {
    const block = blockAt(m, node.plate)
    const feed = role === 'feed'
    const shortName = feed
      ? block.routed
        ? 'MoE'
        : 'FFN'
      : { standard: 'Attention', mla: 'MLA', dsa: 'Gated DSA', kda: 'KDA' }[block.a.method]
    const percent = share(node.count, block.total)
    const repeated = feed
      ? node.children.find((n) => n.role === 'expert')
      : node.children.find((n) => n.role === 'head')
    const n = feed ? m.experts : m.heads
    const product = repeated
      ? `${n} ${feed ? 'experts' : m.kv !== m.heads ? 'queries' : 'heads'} × ${amount(repeated.count)}`
      : `${full(block.hidden)} features`
    const secondary = feed && block.shared ? `${product} · ${block.shared} shared` : product
    const two = band >= 24 && r.w > 135
    const compact = r.w < 245
    const metrics = [`${count} · ${percent}`, count]
    if (!two && r.w > 300) metrics.unshift(`${product} · ${count} · ${percent}`)
    if (two && r.w > 510) metrics.unshift(`${count} params · ${percent}`)
    const names = compact ? [shortName, title] : [title, shortName]
    if (!feed) names.push('Attn')
    label(
      ctx,
      r,
      c,
      names,
      metrics,
      compact ? Math.min(size, 11) : Math.max(9, Math.min(size, band * (two ? 0.42 : 0.62))),
      two ? r.y + band * 0.3 : mid,
    )
    if (two) {
      const small = clamp(Math.min(r.w * 0.042, band * 0.32), 9, 12)
      ctx.font = `430 ${small}px Inter, sans-serif`
      const pad = clamp(r.w * 0.036, 4, 24)
      ctx.fillStyle = ink(tint(c, 0.47), 0.94)
      ctx.textAlign = 'left'
      const options = [secondary, product, repeated ? `${n} × ${amount(repeated.count)}` : product]
      const text = options.find((t) => ctx.measureText(t).width < r.w - 2 * pad)
      if (text) ctx.fillText(text, r.x + pad, r.y + band * 0.743)
    }
    return
  }

  const head = role === 'head'
  const code = leaf(node)
  const local = role === 'expert' ? 'E' + code : code
  const wideHead = head && r.w >= 290 && r.h >= 190
  const fullTitle = role === 'expert' ? 'Expert ' + node.address : head ? 'Head ' + node.address : title
  const metrics = wideHead ? [count] : r.w >= 365 ? [full(node.count) + ' params', count] : [count]
  if (wideHead) {
    label(ctx, r, c, [title], metrics, size, mid)
  } else {
    label(
      ctx,
      r,
      c,
      r.w >= 255 ? [fullTitle, title, local] : [title, local],
      metrics,
      clamp(Math.min(r.w / 10, band * 0.62), 9, 16),
      mid,
    )
  }
}

export function matrixCaption(ctx: Pen, r: Rect, node: Region, c: RGB, top: number, stars = false) {
  if (r.w < 30 || r.h < 14) return
  const t = node.tensor!
  const code = leaf(node)
  const count = amount(node.count)
  const shape = `${full(t.rows)} × ${full(t.cols - Number(t.bias))}${t.bias ? ' + b' : ''}`
  const width = r.w,
    band = top - r.y
  const inline = band < 13 || (r.h < 76 && r.w > 100)
  const size = clamp(Math.min(width * 0.074, r.h * 0.56), 9, 15)
  const metrics = [`${count} params`, count]
  if (width >= 400) metrics.unshift(`${shape} · ${count} params`)
  const titles =
    width > 120 && code.length <= 2 ? [`${code}  ${node.title}`, node.title, code] : [node.title, code]
  // On shallow tiles a short dark strip keeps sibling labels at the same
  // size even when one matrix has twice the vertical room of its neighbors.
  const strip = Math.min(r.h, size + 7)
  const overlaid = inline || band < strip
  const y = r.y + (overlaid ? strip : band) * 0.5
  if (overlaid && !stars) {
    ctx.fillStyle = 'rgba(5,11,21,.84)'
    ctx.fillRect(r.x + 1, r.y + 1, width - 2, strip - 2)
  }
  label(ctx, r, c, titles, metrics, size, y, stars && overlaid)
}
