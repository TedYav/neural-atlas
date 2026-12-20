const paths: Record<string, string> = {
  orbit: '<circle cx="12" cy="12" r="7.25"/><path d="M5 11C-4 21 6 22 15 15S25 1 15 5"/><circle cx="18.7" cy="11.8" r="1.4" fill="currentColor"/>',
  stars: '<path d="M10 3c.9 6.9 1.5 8.4 8 9.5-6.5 1.1-7.1 2.6-8 9.5-.9-6.9-1.5-8.4-8-9.5C8.5 11.4 9.1 9.9 10 3Z"/><path d="M19 2v6m-3-3h6m-2 12v4m-2-2h4"/>',
  compass: '<circle cx="12" cy="12" r="9.25"/><path d="m16.3 7.7-2.6 6-6 2.6 2.6-6z"/>',
  pulse: '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
  cycle:
    '<path d="M3.5 11a8.5 8.5 0 0 1 14.7-4.8L21 9m0-5v5h-5m4.5 4a8.5 8.5 0 0 1-14.7 4.8L3 15m0 5v-5h5"/>',
  sliders:
    '<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2.4"/><circle cx="15" cy="17" r="2.4"/>',
  expand: '<path d="M8 4H4v4m12-4h4v4M4 16v4h4m8 0h4v-4"/>',
  collapse: '<path d="M4 8h4V4m8 0v4h4m0 8h-4v4M8 20v-4H4"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.2 9a2.8 2.8 0 1 1 4.25 2.4c-1.22.72-1.45 1.05-1.45 2.1M12 17h.01"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-5m0-3h.01"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>',
  previousBeat: '<path d="M5 5v14"/><path fill="currentColor" d="M19 5v14L8 12z"/>',
  nextBeat: '<path d="M19 5v14"/><path fill="currentColor" d="M5 5v14l11-7z"/>',
  play: '<path fill="currentColor" stroke="currentColor" d="M6.5 4.8v14.4a.8.8 0 0 0 1.2.7l12-7.2a.8.8 0 0 0 0-1.4l-12-7.2a.8.8 0 0 0-1.2.7Z"/>',
  pause: '<path d="M8 5v14M16 5v14" stroke-width="4"/>',
  move: '<path d="M12 2v20M2 12h20M9 5l3-3 3 3m-6 14 3 3 3-3M5 9l-3 3 3 3m14-6 3 3-3 3"/>',
  mouse: '<rect x="5.5" y="2" width="13" height="20" rx="6.5"/><path d="M12 6v4"/>',
  cursor: '<path d="m4 3 6.8 17 2.3-7 7-2.3zM14 14l6 6"/>',
  minus: '<path d="M5 12h14"/>',
  plus: '<path d="M5 12h14M12 5v14"/>',
  fit: '<path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3"/><rect x="8" y="8" width="8" height="8" rx="1.5"/>',
  dive: '<circle cx="10.5" cy="10.5" r="7.25"/><path d="m16 16 5 5"/><path fill="currentColor" stroke-width="1" d="M9 7.4v6.2l5-3.1z"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  next: '<path d="m9 6 6 6-6 6"/>',
  right: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  back: '<path d="M20 12H4m6-6-6 6 6 6"/>',
  eye: '<path d="M2 12q10-15 20 0-10 15-20 0Z"/><circle cx="12" cy="12" r="3"/>',
  replay: '<path d="M4 10a8 8 0 1 1 1 7M4 5v5h5"/>',
  focus: '<circle cx="12" cy="12" r="7"/><path d="M2 12h5m10 0h5M12 2v5m0 10v5"/>',
  screen: '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="M9 21h6m-3-4v4"/>',
  arrowUp: '<path d="M12 20V4m-6 6 6-6 6 6"/>',
  arrowBack: '<path d="M14 6 8 12l6 6"/>',
  chain: '<path d="M9.5 14.5l5-5M11 6l1.8-1.8a5 5 0 017.1 7.1L18 13M13 18l-1.8 1.8a5 5 0 01-7-7L6 11"/>',
  link: '<path d="M14 4h6v6M20 4l-9 9m0-8H6a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-5"/>',
}

export const icon = (key: string) =>
  `<svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8">${paths[key]}</svg>`

export function addIcons(el: Document | HTMLElement = document) {
  for (const placeholder of el.querySelectorAll<HTMLElement>('[data-icon]')) {
    placeholder.outerHTML = icon(placeholder.dataset.icon!)
  }
}
