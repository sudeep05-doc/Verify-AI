const MAX_IMAGE = 5 * 1024 * 1024
const MAX_SIDE = 2400

// Big phone photos are shrunk in the browser first: faster upload and faster reading,
// and still sharp enough for text.
export function loadImage(file) {
  return new Promise((resolve, reject) => {
    if (!/^image\/(png|jpeg|webp|gif)$/.test(file.type)) return reject(new Error('Please choose a PNG, JPEG, WebP or GIF image.'))
    const reader = new FileReader()
    reader.onerror = () => reject(new Error("That file couldn't be opened."))
    reader.onload = () => {
      const img = new Image()
      img.onerror = () => reject(new Error("That file couldn't be opened as an image."))
      img.onload = () => {
        const scale = Math.min(1, MAX_SIDE / Math.max(img.width, img.height))
        if (scale === 1 && file.size <= MAX_IMAGE * 0.7) return resolve(reader.result)
        const canvas = document.createElement('canvas')
        canvas.width = Math.round(img.width * scale); canvas.height = Math.round(img.height * scale)
        const ctx = canvas.getContext('2d')
        ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.width, canvas.height)
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
        const out = canvas.toDataURL('image/jpeg', 0.92)
        if (out.length * 0.75 > MAX_IMAGE) return reject(new Error('That image is too large. Please use one under 5 MB.'))
        resolve(out)
      }
      img.src = reader.result
    }
    reader.readAsDataURL(file)
  })
}

// A small copy for the conversation: the full picture would not fit in the tab's storage.
export function thumbnail(picture, side = 360) {
  return new Promise(resolve => {
    const img = new Image()
    img.onerror = () => resolve('')
    img.onload = () => {
      const scale = Math.min(1, side / Math.max(img.width, img.height))
      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(img.width * scale)); canvas.height = Math.max(1, Math.round(img.height * scale))
      const ctx = canvas.getContext('2d')
      ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.width, canvas.height)
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
      resolve(canvas.toDataURL('image/jpeg', 0.75))
    }
    img.src = picture
  })
}
