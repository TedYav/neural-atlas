import { expect, test, type Page } from '@playwright/test'
import { gpt, mixtral, pocket, models } from '../src/models.ts'
import { orbitView } from '../src/orbit.ts'
import { starPosition, section } from '../src/draw/starfield.ts'
import { Lens } from '../src/navigate.ts'

const pageURL = new URL('../dist/index.html', import.meta.url).href
const errors = new WeakMap<Page, string[]>()
async function launch(page: Page) {
  const issues: string[] = []
  errors.set(page, issues)
  page.on('pageerror', (error) => issues.push(error.message))
  page.on('request', (r) => {
    if (/^https?:/.test(r.url())) issues.push('Unexpected network request')
  })
  page.on('console', (message) => {
    if (message.type() === 'error') issues.push(message.text())
  })
  await page.goto(pageURL)
  await expect(page.locator('#model-name')).toHaveText('GPT-2 Small')
}
test.beforeEach(async ({ page }) => {
  await launch(page)
})
test.afterEach(async ({ page }) => {
  expect(errors.get(page)).toEqual([])
})

async function choose(page: Page, id: string) {
  await page.locator('#model').click()
  await page.locator(`button[data-model="${id}"]`).click()
  await expect(page.locator('#model-name')).toHaveText(models.find((m) => m.id === id)!.name)
}
async function seek(page: Page, time: number) {
  await page.locator('#seek').evaluate((slider: HTMLInputElement, v) => {
    slider.value = String(v)
    slider.dispatchEvent(new Event('input', { bubbles: true }))
  }, time)
}
async function frame(page: Page) {
  await page.evaluate(
    () => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))),
  )
}
async function fits(page: Page, selector: string) {
  const bounds = await page.locator(selector).boundingBox()
  const v = page.viewportSize()!
  expect(bounds, selector).toBeTruthy()
  expect(bounds!.x, selector).toBeGreaterThanOrEqual(-0.5)
  expect(bounds!.y, selector).toBeGreaterThanOrEqual(-0.5)
  expect(bounds!.x + bounds!.width, selector).toBeLessThanOrEqual(v.width + 0.5)
  expect(bounds!.y + bounds!.height, selector).toBeLessThanOrEqual(v.height + 0.5)
}

test('one offline page, all architectures, stable addresses and a round trip through every scale', async ({
  page,
}) => {
  for (const model of models) {
    await choose(page, model.id)
    const stops = page.locator('#levels button')
    for (let j = 1; j < (await stops.count()); j++) {
      await stops.nth(j).click()
      await expect(stops.nth(j)).toHaveAttribute('aria-current', 'step')
      await expect(page.locator('#in-frame')).toHaveText(/^[1-9][0-9,]* parameter/)
    }
    const first = await page.locator('.equation-card').innerText()
    expect(first).toMatch(/Parameter [\d,]+ of [\d,]+/)
    await page.locator('#reset').click()
    await expect(page.locator('#identity')).toBeVisible()
    await stops.last().click()
    await expect(page.locator('.equation-card')).toHaveText(first, { useInnerText: true })
    await page.keyboard.press('0')
    await expect(page.locator('#readout')).toHaveText('1.0×')
  }
})

test('mouse, drag, keyboard and return controls work on the actual map', async ({ page }) => {
  const bounds = (await page.locator('#flow').boundingBox())!
  const x = bounds.width / 2,
    y = bounds.y + bounds.height * 0.52
  await page.mouse.click(x, y)
  await expect(page.locator('#levels [aria-current=step]')).toHaveText('Layer')
  const first = await page.locator('.trail').innerText()
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(42, y, { steps: 14 })
  await page.mouse.up()
  await expect(page.locator('.trail')).not.toHaveText(first, { useInnerText: true })
  await page.mouse.move(x, y)
  await page.mouse.wheel(0, -340)
  await expect(page.locator('#readout')).not.toHaveText('15×')
  await page.keyboard.press('0')
  await page.keyboard.press('=')
  await expect(page.locator('#readout')).toHaveText('2.0×')
  await page.keyboard.press('Home')
  await expect(page.locator('#readout')).toHaveText('1.0×')
})

test('hello timeline can pause, scrub and return to exploration', async ({ page }) => {
  await page.locator('#hello').click()
  await page.locator('#play-toggle').click()
  await expect(page.locator('#play-toggle')).toHaveAttribute('aria-label', 'Play')
  await page.locator('#follow').click()
  await seek(page, 32)
  await expect(page.locator('#beat-title')).toHaveText('One tiny multiplication')
  await expect(page.locator('#memo')).toContainText('Contribution')
  await expect(page.locator('#run-scale')).not.toHaveText('1.0×')
  await seek(page, 60)
  await expect(page.locator('#result')).toHaveText('Hi!')
  await expect(page.locator('#memo')).toContainText('247,119,360')
  await page.locator('#play-toggle').click()
  await expect(page.locator('#beat-title')).toContainText('You type')
  await page.keyboard.press('Escape')
  await expect(page.locator('#dock')).toBeVisible()
})

test('sparse routes change and the tiny model reuses layers and trains', async ({ page }) => {
  await choose(page, 'mixtral')
  await page.locator('button[data-mode="inference"]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 9)
  await expect(page.locator('.expert-city .on')).toHaveCount(2)
  await seek(page, 18)
  await expect(page.locator('.cache-grid .saved').first()).toBeVisible()
  await page.locator('#run-model').click()
  await page.locator('[data-model="pocket"]').click()
  await page.locator('#loops').selectOption('2')
  await expect(page.locator('.loop-controls')).toContainText('6 visits')
  await page.locator('#loops').selectOption('0')
  await page.locator('button[data-mode="training"]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 12)
  await expect(page.locator('#beat-title')).toHaveText('Backpropagation')
  await seek(page, 24)
  const result = page.locator('#memo .figure')
  await expect(result).toContainText('→')
  const [a, b] = (await result.innerText()).split(' → ').map(Number)
  expect(b).toBeLessThan(a)
  await page.locator('#train-again').click()
  await page.locator('#play-toggle').click()
  await seek(page, 24)
  await expect(result).toHaveText(new RegExp('^' + String(b)))
  await page.locator('#restore').click()
  await seek(page, 24)
  await expect(result).toHaveText(new RegExp('^' + String(a)))
})

test('settings, presentation, sources and help close cleanly', async ({ page }) => {
  await page.locator('#display').click()
  await page.locator('[data-skin="2"]').click()
  await expect(page.locator('[data-skin="2"]')).toHaveAttribute('aria-pressed', 'true')
  await page.locator('#labels').click()
  await expect(page.locator('#annotations')).toBeEmpty()
  await page.locator('#labels').click()
  await page.locator('#ambient').click()
  await expect(page.locator('#top')).toBeHidden()
  await page.keyboard.press('Escape')
  await page.locator('#about').click()
  await expect(page.locator('#modal')).toContainText('124,439,808')
  await page.keyboard.press('Escape')
  await page.locator('#help').click()
  await expect(page.locator('#modal')).toContainText('Find one weight')
  const licenses = page.locator('#modal details.licenses')
  await expect(licenses).toHaveCount(3)
  await expect(licenses.nth(0)).toContainText('Copyright (c) 2026 TedYav')
  await expect(licenses.nth(1)).toContainText('The Inter Project Authors')
  await expect(licenses.nth(2)).toContainText('Copyright 2017 IBM Corp.')
  await expect(page.locator('#modal')).toContainText('Chris Wellons')
  await page.locator('#modal .close').click()
})

test('small screens keep the timeline, navigation and interactive targets in view', async ({ page }) => {
  for (const [width, height] of [
    [320, 568],
    [375, 667],
    [390, 844],
    [768, 1024],
    [844, 390],
    [1280, 720],
  ]) {
    await page.setViewportSize({ width, height })
    await frame(page)
    for (const id of ['#hello', '#model', '#modes', '#scale', '#zoom-controls', '#dive']) await fits(page, id)
    await page.locator('#levels button').last().click()
    await frame(page)
    await fits(page, '.equation-card')
    await fits(page, '#dive')
    await page.locator('#reset').click()
    await page.locator('#hello').click()
    await frame(page)
    for (const id of ['#play-toggle', '#seek', '#leave', '#beat-caption', '#memo']) await fits(page, id)
    await page.locator('#leave').click()
  }
})

test('two-finger touch zoom followed by a tap', async ({ page, context, browserName }) => {
  test.skip(browserName !== 'chromium', 'Native multi-touch injection uses the Chromium DevTools Protocol.')
  await page.setViewportSize({ width: 390, height: 844 })
  const dev = await context.newCDPSession(page)
  await dev.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 2 })
  const touches = (r: number) => [
    { x: 195 - r, y: 426, id: 1 },
    { x: 195 + r, y: 426, id: 2 },
  ]
  await dev.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: touches(32) })
  for (let r = 42; r <= 132; r += 10)
    await dev.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: touches(r) })
  await dev.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
  await expect(page.locator('#readout')).toHaveText(/4\.\d×/)
  await page.locator('#reset').click()
  await expect(page.locator('#readout')).toHaveText('1.0×')
})

test('an isolated Pocket GPT slider trial changes the next token and restores its original weight', async ({
  page,
}) => {
  await page.locator('#levels button').last().click()
  await page.locator('.try-weight').click()
  await expect(page.locator('#winner')).toHaveText('blue')
  const initial = await page.locator('#effect').innerText()
  await page.locator('#dial').press('Home')
  await expect(page.locator('#winner')).toHaveText('black')
  await page.locator('#original').click()
  await expect(page.locator('#winner')).toHaveText('blue')
  expect(await page.locator('#effect').innerText()).toBe(initial)
  await page.locator('.terms summary').click()
  await expect(page.locator('#terms tbody tr')).toHaveCount(12)
  await page.locator('#dial').press('End')
  await page.keyboard.press('Escape')
  await page.locator('.try-weight').click()
  await expect(page.locator('#winner')).toHaveText('blue')
  expect(await page.locator('#effect').innerText()).toBe(initial)
})

test('drag across the scale ruler, inspect an exact weight and pull back', async ({ page }) => {
  const rect = (await page.locator('#scale').boundingBox())!
  const point = (p: number) => page.mouse.move(rect.x + p * rect.width, rect.y + 13, { steps: 5 })
  await point(0)
  await page.mouse.down()
  await point(0.665)
  await expect(page.locator('#levels [aria-current=step]')).toHaveText('Matrix')
  await point(1)
  await page.mouse.up()
  await expect(page.locator('.equation-card')).toBeVisible()
  await page.mouse.down()
  await point(0)
  await page.mouse.up()
  await expect(page.locator('#readout')).toHaveText('1.0×')
  await page.locator('#levels button').nth(1).click()
  await expect(page.locator('#levels [aria-current=step]')).toHaveText('Layer')
})

test('resampling starts at the distribution and replays the same sampled reply', async ({ page }) => {
  await page.locator('button[data-mode="inference"]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 26)
  await page.locator('#sample-again').click()
  await expect(page.locator('#beat-title')).toHaveText('Turn scores into probabilities')
  await page.locator('#play-toggle').click()
  await seek(page, 26)
  await expect(page.locator('#sample-again')).toHaveText('Sample again')
  const result = await page.locator('#result').innerText()
  await seek(page, 0)
  await expect(page.locator('#result')).toHaveText('···')
  await seek(page, 26)
  await expect(page.locator('#result')).toHaveText(result)
})

test('model and display menus can be used entirely by keyboard', async ({ page }) => {
  await page.locator('#model').press('Enter')
  await expect(page.locator('[data-model="gpt2"]')).toBeFocused()
  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Enter')
  await expect(page.locator('#model-name')).toHaveText('SmolLM2 360M')
  await expect(page.locator('#model')).toBeFocused()
  await page.locator('#display').press('Enter')
  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('Enter')
  await expect(page.locator('[data-skin="1"]')).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(page.locator('#display')).toBeFocused()
  await expect(page.locator('#settings')).toBeHidden()
})

test('changing overview style preserves the same parameter and supports the largest sparse layout', async ({
  page,
}) => {
  await choose(page, 'giant')
  await page.locator('#levels button').last().click()
  const before = await page.locator('.address').last().innerText()
  await page.locator('#display').click()
  await page.locator('[data-layout="stars"]').click()
  await page.keyboard.press('Escape')
  await expect(page.locator('.address').last()).toHaveText(before)
  await page.locator('#reset').click()
  await expect(page.locator('#identity')).toBeVisible()
  await page.mouse.move(630, 400)
  await page.mouse.wheel(0, -500)
  await expect(page.locator('#readout')).not.toHaveText('1.0×')
  await page.locator('button[data-mode="inference"]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 9)
  await expect(page.locator('.expert-city .on')).toHaveCount(2)
})

test('the common scale can move between all stops, pause, scrub and return', async ({ page }) => {
  await page.locator('#size-info').click()
  await expect(page.locator('#capacity')).toHaveText('9,954,672,001,024')
  for (const [i, expected] of [
    '1',
    '2,976',
    '260,032',
    '1,961,622',
    '15,191,712',
    '124,439,808',
    '361,821,120',
    '1,100,048,384',
    '3,212,749,824',
    '8,030,261,248',
    '23,572,403,200',
    '46,702,792,704',
    '70,553,706,496',
    '140,620,634,112',
    '405,853,388,800',
    '1,026,408,232,448',
    '2,780,110,363,392',
    '9,954,672,001,024',
  ].entries()) {
    await page.locator(`[data-disc="${i}"]`).click()
    await expect(page.locator('#capacity')).toHaveText(expected)
  }
  await page.locator('#sweep').click()
  await page.locator('#sweep').click()
  await expect(page.locator('#sweep')).toHaveText('Resume')
  await page.locator('#measure').press('End')
  await expect(page.locator('#countdown')).toContainText('315,445 years')
  await page.keyboard.press('Escape')
  await expect(page.locator('#modal')).toBeHidden()
  // Reproduce WebKit's occasional key delivery to the just-hidden range.
  await page.locator('#measure').dispatchEvent('keydown', { key: 'c', bubbles: true })
  await expect(page.locator('#discs')).toBeVisible()
  await page.locator('.close').click()
  await page.keyboard.press('c')
  await expect(page.locator('#discs')).toBeVisible()
  await page.locator('.close').click()
  await expect(page.locator('#model-name')).toHaveText('GPT-2 Small')
})

test('compact phones leave room for closing the experiment and for the selected weight', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 })
  await choose(page, 'pocket')
  await page.locator('#demo-weight').click()
  const collision = await page.locator('#modal').evaluate((dialog) => {
    const close = dialog.querySelector('button.close')!.getBoundingClientRect()
    return Array.from(dialog.querySelectorAll('.eyebrow,h2')).some((title) => {
      const range = document.createRange()
      range.selectNodeContents(title)
      return Array.from(range.getClientRects()).some(
        (r) => r.right > close.left - 4 && r.bottom > close.top - 4 && r.top < close.bottom + 4,
      )
    })
  })
  expect(collision).toBe(false)
  await page.locator('#modal .close').click()
  await page.keyboard.press('0')
  await page.setViewportSize({ width: 802, height: 293 })
  await choose(page, 'giant')
  await page.locator('#levels button').last().click()
  await frame(page)
  const card = (await page.locator('.equation-card').boundingBox())!
  const stage = (await page.locator('#stage').boundingBox())!
  expect(card.x).toBeGreaterThan(stage.x + stage.width / 2 + 32)
  await page.keyboard.press('0')
  await page.locator('#hello').click()
  await page.locator('#play-toggle').click()
  await seek(page, 32)
  await expect(page.locator('#memo .memo-note')).toBeVisible()
  await fits(page, '#memo')
})

test('ordered picker, addressed weight, copy link, local labels and exact block sizes', async ({ page }) => {
  await page.locator('#model').click()
  await expect(page.locator('#model-list [data-model] b')).toHaveText([
    'Pocket GPT',
    'Stories 260K',
    'TinyStories 2M',
    'Stories 15M',
    'GPT-2 Small',
    'SmolLM2 360M',
    'TinyLlama 1.1B',
    'Llama 3.2 3B',
    'Llama 3.1 8B',
    'Mistral Small 24B',
    'Mixtral 8×7B',
    'Llama 3.1 70B',
    'Mixtral 8×22B',
    'Llama 3.1 405B',
    'Kimi K2',
    'Kimi K3.1 Pro',
    'Atlas 10T',
  ])
  await page.keyboard.press('Escape')
  // Use a private clipboard double. Browser tests never touch the system clipboard.
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: async (text: string) => {
          document.body.dataset.copied = text
        },
      },
    })
  })
  const address = '47:04:E:83:227'
  const trail = page.locator('.trail')
  await page.goto(pageURL + '#giant/' + encodeURIComponent(address))
  await expect(trail).toHaveAttribute('data-address', address)
  await expect(trail.locator('b')).toHaveText(address.split(':'))
  await expect(trail.locator('small')).toHaveText(['Block', 'Expert', 'Expand', 'Neuron', 'Weight'])
  const value = await page.locator('.equation-card .value').innerText()
  await page.locator('#share-place').click()
  await expect(page.locator('body')).toHaveAttribute(
    'data-copied',
    'https://tedyav.github.io/neural-atlas/#giant/' + address,
  )
  await trail.locator('.segment').nth(1).click()
  await expect(trail).toHaveAttribute('data-address', '47:04')
  await expect(page.locator('.subject')).toContainText('1,610,612,736')
  await trail.locator('.segment').first().click()
  await expect(trail).toHaveAttribute('data-address', '47')
  await expect(page.locator('#part-scale')).toContainText('768×')
  await page.locator('#part-scale').click()
  await expect(page.locator('.part-column b')).toHaveText(['2,097,152', '1,610,612,736'])
  await expect(page.locator('.part-column span').first()).toHaveText('0.002% of block')
  const [a, b] = await page
    .locator('.part-plot i')
    .evaluateAll((els) => els.map((el) => el.getBoundingClientRect().width))
  // Allow for WebKit's CSS pixel rounding on very small squares.
  expect(Math.abs(b / Math.sqrt(768) - a)).toBeLessThan(0.1)
  await page.locator('[data-compare=block]').click()
  await expect(page.locator('.part-column b')).toHaveText(['570,441,728', '103,080,280,064'])
  await expect(page.locator('.part-column span')).toHaveText(['0.55% of block', '99.45% of block'])
  await page.keyboard.press('Escape')
  await page.locator('#levels button').last().click()
  await expect(trail).toHaveAttribute('data-address', address)
  await expect(page.locator('.equation-card .value')).toHaveText(value)
  await page.goto(pageURL + '#giant/48:04:E:83:227')
  await expect(trail).toHaveAttribute('data-address', '48:04:E:83:227')
  await expect(page.locator('.equation-card .value')).not.toHaveText(value)
  await page.goto(pageURL + '#giant/47:04:E:83:227')
  await expect(page.locator('.equation-card .value')).toHaveText(value)
})

test('long addresses stay clear of the copy button on a compact phone', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 })
  for (const path of [
    'giant/47:04:E:83:227',
    'kimi-k31/IN:IMG:27:QKV:1801:1024',
    'kimi-k31/48:896:G:3072:3584',
    'llama/OUT:L:128256:16384',
  ]) {
    await page.goto(pageURL + '#' + path)
    await expect(page.locator('.trail')).toHaveAttribute('data-address', path.split('/')[1])
    await frame(page)
    for (const s of ['.trail .segment:last-of-type', '#share-place', '.subject', '.equation-card'])
      await fits(page, s)
    const last = (await page.locator('.trail .segment').last().boundingBox())!
    const share = (await page.locator('#share-place').boundingBox())!
    expect(last.y >= share.y + share.height - 0.5 || last.x + last.width <= share.x).toBeTruthy()
    await expect(page.locator('.equation-card')).toContainText('Parameter')
  }
  await page.evaluate(() =>
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined }),
  )
  await page.locator('#share-place').click()
  await expect(page.locator('#place-url')).toHaveValue(
    'https://tedyav.github.io/neural-atlas/#llama/OUT:L:128256:16384',
  )
})

test('Kimi tours distinguish routed experts, shared experts and persistent memory', async ({ page }) => {
  await page.goto(pageURL + '#kimi-k31/47:S02')
  await expect(page.locator('#part-scale')).toContainText('Shared expert')
  await page.locator('#part-scale').click()
  await expect(page.locator('.part-column b').last()).toHaveText('66,060,288')
  await page.locator('[data-compare="part"]').click()
  await expect(page.locator('.part-column b').last()).toHaveText('33,030,144')
  await page.keyboard.press('Escape')
  await page.setViewportSize({ width: 802, height: 293 })
  await page.locator('button[data-mode=inference]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 9)
  await expect(page.locator('.expert-city b')).toHaveCount(896)
  await expect(page.locator('.expert-city .on')).toHaveCount(16)
  await expect(page.locator('#memo h3')).toContainText('2 shared')
  const camera = (await page.locator('.run-lens').boundingBox())!
  expect((await page.locator('#memo').boundingBox())!.y).toBeGreaterThan(camera.y + camera.height)
  await seek(page, 11)
  await expect(page.locator('.cache-grid .memory')).toHaveCount(69)
  await expect(page.locator('.cache-grid span:not(.memory)')).toHaveCount(24)
  const slots = await page.locator('.cache-grid i').count()
  await seek(page, 18)
  await expect(page.locator('.cache-grid i')).toHaveCount(slots + 24)
  await page.keyboard.press('Escape')
  await page.setViewportSize({ width: 1366, height: 820 })
  await page.locator('#hello').click()
  await page.locator('#play-toggle').click()
  await seek(page, 25)
  await expect(page.locator('#beat-caption')).toContainText('512 compressed inputs')
  await seek(page, 60)
  await expect(page.locator('#result')).toHaveText('Hi!')
  await page.keyboard.press('Escape')
  await choose(page, 'kimi-k2')
  await page.locator('button[data-mode=inference]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 9)
  await expect(page.locator('.expert-city b')).toHaveCount(384)
  await expect(page.locator('.expert-city .on')).toHaveCount(8)
})

test('a resize and address jump in one frame resizes every drawing surface', async ({ page }) => {
  await page.goto(pageURL + '#giant/47:04:E:83')
  await expect(page.locator('.trail')).toHaveAttribute('data-address', '47:04:E:83')
  await page.mouse.move(680, 400)
  // A fragment can be processed before the window or ResizeObserver event.
  // Use a single browser task to exercise that ordering on every engine.
  const run = async (height: number) => {
    await page.evaluate((h) => {
      const stage = document.getElementById('stage')!
      stage.style.width = '320px'
      stage.style.height = h + 'px'
      location.hash = h === 405 ? 'giant/47:04:E:83:227' : 'giant/47:04:E:83:228'
      window.dispatchEvent(new Event('hashchange'))
      window.dispatchEvent(new Event('resize'))
    }, height)
    await frame(page)
    const sizes = await page.locator('#stage canvas').evaluateAll((nodes) =>
      nodes.map((node) => {
        const c = node as HTMLCanvasElement,
          dpr = Math.min(2, devicePixelRatio)
        return [c.width / dpr, c.height / dpr]
      }),
    )
    expect(sizes).toEqual(Array.from({ length: 3 }, () => [320, height]))
  }
  await run(405)
  await run(380)
})

test('comparison tabs show the current choice and clear the close target', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 })
  await page.goto(pageURL + '#kimi-k31/48')
  await page.locator('#part-scale').click()
  const modal = page.locator('#modal')
  const hit = await modal.evaluate((dialog) => {
    const close = dialog.querySelector('.close')!.getBoundingClientRect()
    const title = document.createRange()
    title.selectNodeContents(dialog.querySelector('h2')!)
    return [...title.getClientRects()].some(
      (r) => r.right > close.left - 4 && r.bottom > close.top - 4 && r.top < close.bottom + 4,
    )
  })
  expect(hit).toBe(false)
  for (const mode of ['part', 'shared', 'block']) {
    await page.locator('[data-compare="' + mode + '"]').click()
    await page.mouse.move(0, 0)
    const tab = modal.locator('[aria-pressed=true]')
    await expect(tab).toHaveAttribute('data-compare', mode)
    const background = (n: HTMLElement) => getComputedStyle(n).backgroundColor
    expect(await tab.evaluate(background)).not.toEqual(
      await modal.locator('[aria-pressed=false]').first().evaluate(background),
    )
  }
})

test('a settled link follows navigation without adding history for each zoom', async ({ page }) => {
  await page.goto(pageURL + '#giant/47:04:E:83:227')
  const trail = page.locator('.trail')
  await expect(trail).toHaveAttribute('data-address', '47:04:E:83:227')
  const length = await page.evaluate(() => history.length)
  await trail.locator('.segment').nth(1).click()
  await expect(page).toHaveURL(pageURL + '#giant/47:04')
  expect(await page.evaluate(() => history.length)).toBe(length)
  await page.reload()
  await expect(trail).toHaveAttribute('data-address', '47:04')
  await page.keyboard.press('0')
  await expect(page).toHaveURL(pageURL + '#giant')
  await choose(page, 'kimi-k2')
  await expect(page).toHaveURL(pageURL + '#kimi-k2')
  await choose(page, 'gpt2')
  await expect(page).toHaveURL(pageURL)
})

test('a short landscape player keeps the bottom of the model menu reachable', async ({ page }) => {
  await page.setViewportSize({ width: 802, height: 293 })
  await page.locator('button[data-mode=inference]').click()
  await page.locator('#play-toggle').click()
  await page.locator('#run-model').click()
  await fits(page, '#model-list')
  const list = (await page.locator('#model-list').boundingBox())!
  const header = (await page.locator('#top').boundingBox())!
  expect(list.y).toBeGreaterThanOrEqual(header.y + header.height)
  await page.locator('#model-list').evaluate((node) => (node.scrollTop = node.scrollHeight))
  await fits(page, '#compare')
  await page.locator('#compare').click()
  await expect(page.locator('#discs')).toBeVisible()
})

// Sample the actual layers separately so a change in the HUD cannot pass
// a rendering check. No reference screenshot or device fonts required.
async function pixels(page: Page, id: string) {
  await frame(page)
  return page.locator(id).evaluate((canvas: HTMLCanvasElement) => {
    const { width, height } = canvas
    const data = canvas.getContext('2d')!.getImageData(0, 0, width, height).data
    let hash = 0,
      bright = 0,
      red = 0,
      green = 0
    for (let i = 0; i < data.length; i += 28) {
      hash = Math.imul(hash, 31) + data[i] + 2 * data[i + 1] + 3 * data[i + 2] + data[i + 3]
      if (data[i + 3] > 100) {
        bright++
        red += data[i]
        green += data[i + 1]
      }
    }
    return { hash, bright, red, green }
  })
}

test('Starfield changes the rendering at model, expert and neuron scales without changing the address', async ({
  page,
}) => {
  for (const address of ['', '/47:04', '/47:04:E:83']) {
    await page.goto(pageURL + '#giant' + address)
    await page.mouse.move(10, 10)
    await page.evaluate(() => document.fonts.ready)
    const trail = page.locator('.trail')
    const before = await pixels(page, '#network')
    await page.locator('#starfield').click()
    await expect(page.locator('#starfield')).toHaveAttribute('aria-pressed', 'true')
    const after = await pixels(page, '#network')
    expect(after.hash).not.toBe(before.hash)
    expect(after.bright).toBeGreaterThan(30)
    if (address) await expect(trail).toHaveAttribute('data-address', address.slice(1))
    await page.keyboard.press('s')
    expect((await pixels(page, '#network')).hash).toBe(before.hash)
  }
})

test('paused Starfield playback keeps the same paths on rewind and reverses color during backprop', async ({
  page,
}) => {
  await choose(page, 'mixtral')
  await page.keyboard.press('s')
  await page.locator('button[data-mode=inference]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 8.3)
  const a = await pixels(page, '#network')
  const pulse = await pixels(page, '#flow')
  expect(pulse.green).toBeGreaterThan(pulse.red)
  await seek(page, 19.5)
  expect((await pixels(page, '#network')).hash).not.toBe(a.hash)
  await seek(page, 8.3)
  expect(await pixels(page, '#flow')).toEqual(pulse)
  expect(await pixels(page, '#network')).toEqual(a)
  await page.locator('button[data-mode=training]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 11)
  const backward = await pixels(page, '#flow')
  expect(backward.red).toBeGreaterThan(backward.green)
  await page.keyboard.press('Escape')
  await expect(page.locator('#starfield')).toHaveAttribute('aria-pressed', 'true')
})

test('each overview supports rotation by pointer and keyboard, returning to its own flat view', async ({
  page,
}) => {
  const bounds = (await page.locator('#flow').boundingBox())!
  const x = bounds.width * 0.5,
    y = bounds.y + bounds.height * 0.5
  for (const layout of ['sheets', 'starfield', 'stars']) {
    await page.locator('#display').click()
    await page.locator('[data-layout="' + layout + '"]').click()
    await page.keyboard.press('Escape')
    const flat = await pixels(page, '#network')
    await page.keyboard.press('r')
    await expect(page.locator('#orbit')).toHaveAttribute('aria-pressed', 'true')
    const start = await pixels(page, '#network')
    expect(start.hash).not.toBe(flat.hash)
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + 149, y - 80, { steps: 9 })
    await page.mouse.up()
    const tilted = await pixels(page, '#network')
    expect(tilted.hash).not.toBe(start.hash)
    expect(tilted.bright).toBeGreaterThan(15)
    await expect(page.locator('#readout')).toHaveText('1.0×')
    await page.keyboard.press('ArrowRight')
    expect((await pixels(page, '#network')).hash).not.toBe(tilted.hash)
    await page.locator('#straighten').click()
    await page.keyboard.press('r')
    await expect(page.locator('#orbit-tools')).toBeHidden()
    await expect(page.locator('#annotations .index')).toHaveCount(gpt.layers)
    // Rebuilding the crystal textures can move anti-aliased edge pixels
    // across a color threshold in WebKit. Compare the covered area.
    const restored = await pixels(page, '#network')
    expect(Math.abs(restored.bright / flat.bright - 1)).toBeLessThan(0.02)
  }
})

test('a 3D link, a picked star, and a round trip to a single scalar keep their place', async ({ page }) => {
  const appearance = '?view=starfield&palette=ember&orbit=131,17'
  await page.goto(pageURL + '#gpt2' + appearance)
  await expect(page.locator('#orbit-tools')).toBeVisible()
  await expect(page.locator('#starfield')).toHaveAttribute('aria-pressed', 'true')
  await page.evaluate(() =>
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined }),
  )
  await page.locator('#share-model').click()
  await expect(page.locator('#place-url')).toHaveValue(
    'https://tedyav.github.io/neural-atlas/#gpt2' + appearance,
  )
  await page.keyboard.press('Escape')
  const box = (await page.locator('#flow').boundingBox())!
  const l = new Lens(gpt, { w: box.width, h: box.height, dpr: 1 })
  const p = orbitView(l, { yaw: (131 * Math.PI) / 180, pitch: (17 * Math.PI) / 180 })
  const star = starPosition(p, gpt, 9, 14, section(gpt, 9).count)
  const x = star.x + box.x,
    y = star.y + box.y
  await page.mouse.move(x, y)
  await expect(page.locator('#hint')).toContainText('Block 09')
  await page.mouse.click(x, y)
  await expect(page.locator('.trail')).toHaveAttribute('data-address', '09')
  await expect(page.locator('#orbit-tools')).toBeHidden()
  await page.locator('#levels button').last().click()
  await expect(page.locator('.equation-card .value')).toBeVisible()
  const at = await page.locator('.trail').getAttribute('data-address')
  const scalar = await page.locator('.equation-card .value').innerText()
  await expect(page).toHaveURL(pageURL + '#gpt2/' + at + appearance)
  await page.reload()
  await expect(page.locator('.trail')).toHaveAttribute('data-address', at!)
  await expect(page.locator('.equation-card .value')).toHaveText(scalar)
  await page.keyboard.press('0')
  await expect(page.locator('#orbit-tools')).toBeVisible()
  await page.mouse.move(x, y)
  await page.mouse.wheel(0, -400)
  await expect(page.locator('.trail')).toHaveAttribute('data-address', '09')
  await page.keyboard.press('0')
  await page.goto(pageURL + '#giant/47')
  await expect(page.locator('#starfield')).toHaveAttribute('aria-pressed', 'false')
  await expect(page.locator('.trail')).toHaveAttribute('data-address', '47')
})

test('spin respects reduced motion on load and stops when the user rotates by hand', async ({ page }) => {
  await page.goto(pageURL + '#mixtral?view=starfield&orbit=spin')
  const spin = page.locator('#spin')
  await expect(spin).toHaveAttribute('aria-pressed', 'false')
  await spin.click()
  await expect(spin).toHaveAttribute('aria-pressed', 'true')
  const moving = await pixels(page, '#network')
  expect((await pixels(page, '#network')).hash).not.toBe(moving.hash)
  await page.mouse.move(600, 485)
  await page.mouse.down()
  await page.mouse.move(555, 510, { steps: 4 })
  await page.mouse.up()
  await expect(spin).toHaveAttribute('aria-pressed', 'false')
  const fixed = await pixels(page, '#network')
  expect(await pixels(page, '#network')).toEqual(fixed)
  await spin.click()
  await page.keyboard.press('p')
  await expect(page.locator('#orbit-tools')).toBeHidden()
  await expect(page.locator('#top')).toBeHidden()
  const cinema = await pixels(page, '#network')
  expect((await pixels(page, '#network')).hash).not.toBe(cinema.hash)
  await page.keyboard.press('Escape')
  await expect(page.locator('#orbit-tools')).toBeVisible()
})

test('one-finger orbit and a two-finger pinch stay separate on a phone', async ({
  page,
  context,
  browserName,
}) => {
  test.skip(browserName !== 'chromium', 'Uses native multitouch injection.')
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto(pageURL + '#mixtral?view=starfield&orbit=42,-8')
  const dev = await context.newCDPSession(page)
  await dev.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 2 })
  const move = (
    type: 'touchStart' | 'touchMove' | 'touchEnd',
    touchPoints: { x: number; y: number; id: number }[],
  ) => dev.send('Input.dispatchTouchEvent', { type, touchPoints })
  const before = await pixels(page, '#network')
  await move('touchStart', [{ x: 155, y: 440, id: 1 }])
  for (let i = 0; i < 6; i++) await move('touchMove', [{ x: 155 + i * 14, y: 440 + i * 4, id: 1 }])
  await move('touchEnd', [])
  expect((await pixels(page, '#network')).hash).not.toBe(before.hash)
  await expect(page.locator('#readout')).toHaveText('1.0×')
  const touches = (r: number) => [
    { x: 195 - r, y: 432, id: 1 },
    { x: 195 + r, y: 432, id: 2 },
  ]
  await move('touchStart', touches(35))
  for (let r = 45; r <= 135; r += 10) await move('touchMove', touches(r))
  await move('touchEnd', [])
  await expect(page.locator('#readout')).toHaveText(/3\.9×/)
  await expect(page.locator('#orbit-tools')).toBeHidden()
  await page.locator('#levels button').last().click()
  await expect(page.locator('.equation-card')).toBeVisible()
  await page.locator('#reset').click()
  await expect(page.locator('#orbit-tools')).toBeVisible()
})

test('presentation replays one live training step and returns to the same player', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto(pageURL + '#pocket?view=starfield&orbit=42,-8')
  await page.locator('button[data-mode=training]').click()
  await page.locator('#play-toggle').click()
  await seek(page, 23.94)
  await expect(page.locator('#memo .figure')).toContainText('→')
  const result = await page.locator('#memo .figure').innerText()
  await page.locator('#display').click()
  await page.locator('#ambient').click()
  await expect(page.locator('#transport')).toBeHidden()
  await expect(page.locator('#playback')).toBeHidden()
  await expect(page.locator('#orbit-tools')).toBeHidden()
  await expect(page.locator('#flow')).toHaveJSProperty('clientHeight', 844)
  await page.keyboard.press('Space')
  await page.waitForTimeout(250)
  await page.keyboard.press('p')
  await expect(page.locator('#play-toggle')).toHaveAttribute('aria-label', 'Pause')
  await page.locator('#play-toggle').click()
  await expect(page.locator('#elapsed')).toHaveText(/0:0[01]/)
  await seek(page, 23.95)
  await page.keyboard.press('p')
  await page.keyboard.press('Space')
  await page.waitForTimeout(250)
  await page.keyboard.press('Escape')
  await page.locator('#play-toggle').click()
  await seek(page, 24)
  await expect(page.locator('#memo .figure')).toHaveText(result)
  await page.locator('#train-again').click()
  await expect(page.locator('.run-source')).toHaveText('Live · step 2')
  await page.keyboard.press('Escape')
  await expect(page.locator('#model-name')).toHaveText('Pocket GPT')
})

test('continuous spin never replaces an incoming address with the old model', async ({ page }) => {
  for (const [before, after] of [
    ['gpt2', 'mixtral'],
    ['giant', 'pocket'],
    ['mixtral', 'llama-8b'],
  ]) {
    await page.goto(pageURL + '#' + before + '?view=starfield&orbit=42,-8')
    await expect(page.locator('#model-name')).toHaveText(models.find((m) => m.id === before)!.name)
    await frame(page)
    const hash = '#' + after + '?view=starfield&orbit=21,19'
    // Change fragments during the same rendering opportunity as an animated
    // paint. The hash has changed already when the old frame gets its turn.
    await page.evaluate(
      (h) =>
        new Promise<void>((done) =>
          requestAnimationFrame(() => {
            requestAnimationFrame(() => {
              location.hash = h
              done()
            })
            document.querySelector<HTMLButtonElement>('#spin')!.click()
          }),
        ),
      hash,
    )
    await expect(page.locator('#model-name')).toHaveText(models.find((m) => m.id === after)!.name)
    await expect(page).toHaveURL(pageURL + hash)
    await expect(page.locator('#spin')).toHaveAttribute('aria-pressed', 'false')
  }
})

test('select a routed expert or a live neuron by its star in 3D', async ({ page }) => {
  for (const [m, i, j, address] of [
    [mixtral, 16, 2, '16:03'],
    [pocket, 1, 12, '01:E:13'],
  ] as const) {
    await page.goto(pageURL + '#' + m.id + '?view=starfield&orbit=31,-12')
    await expect(page.locator('#orbit-tools')).toBeVisible()
    if (m === mixtral) {
      await page.locator('button[data-mode="inference"]').click()
      await page.locator('#play-toggle').click()
      await seek(page, 9)
      await expect(page.locator('.expert-city .on').first()).toHaveText('3')
    }
    const { width, height, y } = (await page.locator('#flow').boundingBox())!
    const lens = new Lens(m, { w: width, h: height, dpr: 1, playback: m === mixtral })
    const q = starPosition(
      orbitView(lens, { yaw: (31 * Math.PI) / 180, pitch: (-12 * Math.PI) / 180 }),
      m,
      i,
      j,
      section(m, i).count,
    )
    await page.mouse.move(q.x, q.y + y)
    const hint = page.locator('#hint')
    await expect(hint).toContainText(address)
    await expect(hint).toContainText(m === mixtral ? 'Active for this token' : 'After GELU')
    await page.mouse.click(q.x, q.y + y)
    if (m === mixtral) {
      await expect(page.locator('#run-scale')).not.toHaveText('1.0×')
      await page.keyboard.press('Escape')
    } else await expect(page.locator('.trail')).toHaveAttribute('data-address', address)
  }
})

test('a reversed edge stays under the wheel through alignment and deep zoom', async ({ page }) => {
  await page.goto(pageURL + '#mixtral?view=starfield&orbit=180,0')
  await expect(page.locator('#orbit-tools')).toBeVisible()
  const trail = page.locator('.trail')
  await page.mouse.move(1080, 460)
  await expect(page.locator('#hint')).toContainText('02:')
  for (const wheel of [-220, -185, -360]) {
    await page.mouse.wheel(0, wheel)
    // Wheel motion eases for up to 250ms after each input.
    await page.waitForTimeout(330)
    expect(await trail.getAttribute('data-address')).toMatch(/^02($|:)/)
  }
  await page.keyboard.press('0')
  await expect(page.locator('#orbit-tools')).toBeVisible()
  await page.mouse.move(1290, 410)
  await page.mouse.wheel(0, -430)
  await page.waitForTimeout(330)
  expect(await trail.getAttribute('data-address')).toMatch(/^IN($|:)/)
})

test('scroll and navigation shortcuts cannot knock a presentation off its follow camera', async ({
  page,
}) => {
  await page.goto(pageURL + '#mixtral?view=starfield&orbit=42,-8')
  await page.locator('#hello').click()
  await page.locator('#play-toggle').click()
  await page.locator('#follow').click()
  await expect(page.locator('#follow')).toHaveAttribute('aria-pressed', 'true')
  await page.keyboard.press('p')
  await expect(page.locator('#playback')).toBeHidden()
  await page.mouse.move(690, 410)
  await page.mouse.wheel(0, -120)
  await page.mouse.wheel(-80, 0)
  for (const key of ['=', '0', 'ArrowUp', '?']) await page.keyboard.press(key)
  await expect(page.locator('#modal')).toBeHidden()
  await page.keyboard.press('p')
  await expect(page.locator('#follow')).toHaveAttribute('aria-pressed', 'true')
  await seek(page, 32)
  await expect(page.locator('#run-scale')).not.toHaveText('1.0×')
})

test('turning 3D on inside a tiny model finishes the pullback before tilting', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.goto(pageURL + '#pocket/01?view=starfield')
  await expect(page.locator('.trail')).toHaveAttribute('data-address', '01')
  await page.locator('#orbit').click()
  await expect(page.locator('#orbit-tools')).toBeVisible()
  await expect(page.locator('#readout')).toHaveText('1.0×')
  await expect(page).toHaveURL(pageURL + '#pocket?view=starfield&orbit=42,-8')
  await page.locator('#levels button').last().click()
  await expect(page.locator('.equation-card')).toBeVisible()
  await expect(page.locator('#orbit-tools')).toBeHidden()
})
