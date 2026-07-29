import { useCallback, useState } from 'react'
import { API_BASE_URL } from '../services/api'

export type UploadState = 'idle' | 'uploading' | 'complete' | 'error'

export function useFileUpload() {
  const [state, setState] = useState<UploadState>('idle')
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const upload = useCallback((file: File) => {
    return new Promise<{filename: string, size_bytes: number, status: string}>((resolve, reject) => {
      setState('uploading')
      setProgress(0)
      setError(null)

      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE_URL}/upload`)
      
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100)
          setProgress(percent)
        }
      }
      
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const result = JSON.parse(xhr.responseText)
            setState('complete')
            setProgress(100)
            resolve(result)
          } catch (e) {
            setState('error')
            setError('Invalid response from server')
            reject(e)
          }
        } else {
          setState('error')
          try {
            const err = JSON.parse(xhr.responseText)
            setError(err.detail || `HTTP Error ${xhr.status}`)
          } catch {
            setError(`HTTP Error ${xhr.status}`)
          }
          reject(new Error(`HTTP Error ${xhr.status}`))
        }
      }
      
      xhr.onerror = () => {
        setState('error')
        setError('Network error occurred during upload')
        reject(new Error('Network error'))
      }
      
      const formData = new FormData()
      formData.append('file', file)
      xhr.send(formData)
    })
  }, [])

  return { state, progress, error, upload, setState }
}
