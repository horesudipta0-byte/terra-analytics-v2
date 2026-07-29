/**
 * Typed HTTP client for Terra Analytics V2's FastAPI endpoints.
 */
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1'

export class ApiError extends Error {
  constructor(message: string, public readonly status?: number) {
    super(message)
    this.name = 'ApiError'
  }
}

export interface FileRecord {
  name: string
  size_bytes: number
  extension: string
}

export interface FileListResponse {
  files: FileRecord[]
  total: number
}

export interface JobStatusResponse {
  job_id: string
  status: string
  progress: int
  current_step: string
  steps_completed: string[]
  error: string | null
  download_ready: boolean
  outputs?: Record<string, string>
}

export interface ProcessRequestPayload {
  dsm_filename: string
  dtm_filename: string
  las_filename?: string
  ortho_filename?: string
  project_name?: string
  client_name?: string
  location_info?: Record<string, string>
  survey_info?: Record<string, string>
  contour_minor?: number
  contour_major?: number
  building_threshold?: number
  canopy_threshold?: number
  min_area?: number
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { cache: 'no-store', ...init })
  } catch {
    throw new ApiError('Unable to reach Terra Analytics. Confirm that the API is running on localhost:8000.')
  }

  if (!response.ok) {
    const payload = await response.json().catch(() => null) as { detail?: string } | null
    throw new ApiError(payload?.detail ?? `Request failed with status ${response.status}.`, response.status)
  }
  return response.json() as Promise<T>
}

export const api = {
  // Simple single-file upload
  uploadFile: async (file: File) => {
    const body = new FormData()
    body.append('file', file, file.name)
    return request<{filename: string, size_bytes: number, status: string}>('/upload', {
      method: 'POST',
      body
    })
  },
  
  listFiles: () => request<FileListResponse>('/files'),
  
  deleteFile: (filename: string) => request<{status: string}>(`/files/${encodeURIComponent(filename)}`, { method: 'DELETE' }),
  
  startProcess: (payload: ProcessRequestPayload) => request<{job_id: string, status: string}>('/process', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  }),
  
  getJobStatus: (jobId: string) => request<JobStatusResponse>(`/jobs/${jobId}`),
  
  listJobs: () => request<{jobs: JobStatusResponse[], total: number}>('/jobs'),
  
  getDownloadUrl: (jobId: string) => `${API_BASE_URL}/jobs/${jobId}/download`,
  
  getOutputUrl: (jobId: string, label: string) => `${API_BASE_URL}/jobs/${jobId}/output/${encodeURIComponent(label)}`
}
