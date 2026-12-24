// Reads two facts from a photo's hidden data (EXIF) in the browser, before the photo is shrunk:
// the day it was taken and the program that last saved it. The location is never read.
const TAGS = { taken: 0x9003, software: 0x0131, more: 0x8769 }

function readTags(view, tiff, offset, little, wanted) {
  const found = {}
  if (offset + 2 > view.byteLength) return found
  const count = Math.min(view.getUint16(offset, little), 200)
  for (let i = 0; i < count; i++) {
    const at = offset + 2 + i * 12
    if (at + 12 > view.byteLength) break
    const tag = view.getUint16(at, little)
    if (!wanted.includes(tag)) continue
    const type = view.getUint16(at + 2, little), size = view.getUint32(at + 4, little)
    if (type === 4) found[tag] = view.getUint32(at + 8, little)
    if (type === 2 && size < 200) {
      const start = size <= 4 ? at + 8 : tiff + view.getUint32(at + 8, little)
      if (start + size > view.byteLength) continue
      found[tag] = String.fromCharCode(...new Uint8Array(view.buffer, view.byteOffset + start, size)).split('\0')[0].trim()
    }
  }
  return found
}

export function photoInfo(buffer) {
  const info = {}
  try {
    const view = new DataView(buffer)
    if (view.byteLength < 12 || view.getUint16(0) !== 0xffd8) return info   // JPEG only
    let at = 2
    while (at + 10 < view.byteLength && view.getUint8(at) === 0xff) {
      const marker = view.getUint16(at), length = view.getUint16(at + 2)
      if (marker === 0xffda || length < 2) break
      if (marker === 0xffe1 && view.getUint32(at + 4) === 0x45786966) {     // "Exif"
        const tiff = at + 10, little = view.getUint16(tiff) === 0x4949
        const first = readTags(view, tiff, tiff + view.getUint32(tiff + 4, little), little, [TAGS.software, TAGS.more])
        const more = first[TAGS.more] ? readTags(view, tiff, tiff + first[TAGS.more], little, [TAGS.taken]) : {}
        const day = /^(\d{4}):(\d{2}):(\d{2})/.exec(more[TAGS.taken] || '')
        if (day && day[1] > '1990' && day[2] >= '01' && day[2] <= '12') info.taken = `${day[1]}-${day[2]}-${day[3]}`
        const software = (first[TAGS.software] || '').replace(/[^\x20-\x7e]/g, '').slice(0, 60)
        if (/[a-z]{3}/i.test(software)) info.software = software
        break
      }
      at += 2 + length
    }
  } catch { /* broken hidden data: say nothing about it */ }
  return info
}
