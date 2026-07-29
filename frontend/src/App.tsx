import { useEffect, useState, useRef } from 'react'
import { api, type FileRecord, type JobStatusResponse } from './services/api'
import { useFileUpload } from './hooks/useFileUpload'
import './styles.css'

export default function App() {
  const [files, setFiles] = useState<FileRecord[]>([])
  const [jobs, setJobs] = useState<JobStatusResponse[]>([])
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const pollInterval = useRef<number>()

  const { upload, progress: uploadProgress, state: uploadState, error: uploadError, setState: setUploadState } = useFileUpload()

  // Form state
  const [dsm, setDsm] = useState<string>('')
  const [dtm, setDtm] = useState<string>('')
  const [las, setLas] = useState<string>('')
  const [ortho, setOrtho] = useState<string>('')
  const [projectName, setProjectName] = useState('SURFACE AND CONTOUR MAP')

  useEffect(() => {
    fetchFiles()
    fetchJobs()
    const timer = setInterval(fetchJobs, 3000)
    return () => clearInterval(timer)
  }, [])

  const fetchFiles = async () => {
    try {
      const res = await api.listFiles()
      setFiles(res.files)
      
      // Auto-select if empty
      if (!dsm) setDsm(res.files.find(f => f.name.toLowerCase().includes('dsm'))?.name || '')
      if (!dtm) setDtm(res.files.find(f => f.name.toLowerCase().includes('dtm'))?.name || '')
    } catch (e) {
      console.error(e)
    }
  }

  const fetchJobs = async () => {
    try {
      const res = await api.listJobs()
      
      // Fetch detailed status for each job
      const detailedJobs = await Promise.all(
        res.jobs.map(j => api.getJobStatus(j.job_id).catch(() => j))
      )
      
      setJobs(detailedJobs as JobStatusResponse[])
      
      if (!activeJobId && detailedJobs.length > 0) {
        setActiveJobId(detailedJobs[0].job_id)
      }
    } catch (e) {
      console.error(e)
    }
  }

  const handleFileDrop = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files?.length) return
    const file = e.target.files[0]
    try {
      await upload(file)
      await fetchFiles()
      
      // Auto-assign based on name
      const lower = file.name.toLowerCase()
      if (lower.includes('dsm')) setDsm(file.name)
      else if (lower.includes('dtm')) setDtm(file.name)
      else if (lower.includes('las') || lower.includes('laz')) setLas(file.name)
      else if (lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png')) setOrtho(file.name)
      else if (lower.includes('tif')) setOrtho(file.name)
      
    } catch (e) {
      console.error(e)
    }
    e.target.value = ''
  }

  const handleDelete = async (filename: string) => {
    try {
      await api.deleteFile(filename)
      await fetchFiles()
      if (dsm === filename) setDsm('')
      if (dtm === filename) setDtm('')
      if (las === filename) setLas('')
      if (ortho === filename) setOrtho('')
    } catch (e) {
      console.error(e)
    }
  }

  const handleGenerate = async () => {
    if (!dsm || !dtm) {
      alert("DSM and DTM are required.")
      return
    }
    try {
      const res = await api.startProcess({
        dsm_filename: dsm,
        dtm_filename: dtm,
        las_filename: las || undefined,
        ortho_filename: ortho || undefined,
        project_name: projectName
      })
      setActiveJobId(res.job_id)
      fetchJobs()
    } catch (e: any) {
      alert(`Failed to start job: ${e.message}`)
    }
  }

  const activeJob = jobs.find(j => j.job_id === activeJobId)

  return (
    <div className="app-container">
      <header className="header">
        <h1>Terra Analytics V2</h1>
        <span className="subtitle">Automated Survey Map Generation</span>
      </header>

      <main className="main-content">
        <div className="left-panel">
          <h2>1. Source Data</h2>
          
          <div className="upload-box">
            <input type="file" id="fileUpload" onChange={handleFileDrop} accept=".tif,.tiff,.las,.laz,.geotiff,.jpg,.jpeg,.png" />
            <label htmlFor="fileUpload" className="upload-label">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
              <span>Upload DSM, DTM, LAS, TIF, or JPG files</span>
            </label>
            {uploadState === 'uploading' && (
              <div className="progress-bar">
                <div className="progress-fill" style={{width: `${uploadProgress}%`}}></div>
              </div>
            )}
            {uploadError && <div className="error-text">{uploadError}</div>}
          </div>

          <div className="file-list">
            <h3>Uploaded Files</h3>
            {files.length === 0 ? <p className="empty-text">No files uploaded yet.</p> : (
              <ul>
                {files.map(f => (
                  <li key={f.name}>
                    <span className="filename" title={f.name}>{f.name}</span>
                    <div className="file-actions">
                      <span className="filesize">{(f.size_bytes / 1024 / 1024).toFixed(1)} MB</span>
                      <button onClick={() => handleDelete(f.name)} className="delete-btn">×</button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <h2>2. Configuration</h2>
          <div className="config-form">
            <div className="form-group">
              <label>Project Name</label>
              <input type="text" value={projectName} onChange={e => setProjectName(e.target.value)} />
            </div>
            <div className="form-group">
              <label>Select DSM (Required)</label>
              <select value={dsm} onChange={e => setDsm(e.target.value)}>
                <option value="">-- Select DSM --</option>
                {files.filter(f => f.extension.includes('tif')).map(f => (
                  <option key={f.name} value={f.name}>{f.name}</option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label>Select DTM (Required)</label>
              <select value={dtm} onChange={e => setDtm(e.target.value)}>
                <option value="">-- Select DTM --</option>
                {files.filter(f => f.extension.includes('tif')).map(f => (
                  <option key={f.name} value={f.name}>{f.name}</option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label>Select Point Cloud (Optional)</label>
              <select value={las} onChange={e => setLas(e.target.value)}>
                <option value="">-- None --</option>
                {files.filter(f => f.extension.includes('las') || f.extension.includes('laz')).map(f => (
                  <option key={f.name} value={f.name}>{f.name}</option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label>Select Orthomosaic (Optional — TIF or JPG)</label>
              <select value={ortho} onChange={e => setOrtho(e.target.value)}>
                <option value="">-- None --</option>
                {files.filter(f => f.extension.includes('tif') || f.extension.includes('jpg') || f.extension.includes('jpeg') || f.extension.includes('png')).map(f => (
                  <option key={f.name} value={f.name}>{f.name}</option>
                ))}
              </select>
            </div>
            <button className="generate-btn" onClick={handleGenerate} disabled={!dsm || !dtm}>
              Generate Survey Map
            </button>
          </div>
        </div>

        <div className="right-panel">
          <h2>3. Job Status & Deliverables</h2>
          
          <div className="job-tabs">
            {jobs.map(j => (
              <button 
                key={j.job_id} 
                className={`job-tab ${j.job_id === activeJobId ? 'active' : ''} ${j.status}`}
                onClick={() => setActiveJobId(j.job_id)}
              >
                Job {j.job_id.substring(0,6)}
                <span className="status-dot"></span>
              </button>
            ))}
            {jobs.length === 0 && <span className="empty-text">No jobs yet</span>}
          </div>

          {activeJob ? (
            <div className="job-details">
              <div className="status-header">
                <h3>Status: <span className={`status-badge ${activeJob.status}`}>{activeJob.status.toUpperCase()}</span></h3>
                <span className="progress-text">{activeJob.progress}%</span>
              </div>
              
              <div className="progress-bar lg">
                <div className="progress-fill" style={{width: `${activeJob.progress}%`}}></div>
              </div>
              
              <p className="current-step">{activeJob.current_step || 'Waiting...'}</p>
              
              {activeJob.error && (
                <div className="error-box">{activeJob.error}</div>
              )}

              <div className="steps-list">
                <h4>Pipeline Steps</h4>
                <ul>
                  <li><span className={`check ${activeJob.steps_completed?.includes('nDSM computation') ? 'done' : ''}`}>✓</span> nDSM computation</li>
                  <li><span className={`check ${activeJob.steps_completed?.includes('Contour generation') ? 'done' : ''}`}>✓</span> Contour generation (GDAL)</li>
                  <li><span className={`check ${activeJob.steps_completed?.includes('Point cloud classification') ? 'done' : ''}`}>✓</span> Point cloud classification</li>
                  <li><span className={`check ${activeJob.steps_completed?.some(s => s.includes('feature') || s.includes('Feature') || s.includes('Vision')) ? 'done' : ''}`}>✓</span> Vision feature extraction</li>
                  <li><span className={`check ${activeJob.steps_completed?.includes('CAD export') ? 'done' : ''}`}>✓</span> DXF CAD drawing</li>
                  <li><span className={`check ${activeJob.steps_completed?.includes('Map composition') ? 'done' : ''}`}>✓</span> PDF survey map</li>
                  <li><span className={`check ${activeJob.steps_completed?.includes('Packaging') ? 'done' : ''}`}>✓</span> Final packaging</li>
                </ul>
              </div>

              {activeJob.download_ready && (
                <div className="download-section">
                  <h4>Deliverables Ready</h4>
                  <a href={api.getDownloadUrl(activeJob.job_id)} className="download-btn primary" download>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
                    Download Full Package (ZIP)
                  </a>
                  
                  <div className="individual-downloads">
                    {activeJob.outputs && Object.entries(activeJob.outputs).map(([key, filename]) => (
                      <a key={key} href={api.getOutputUrl(activeJob.job_id, key)} className="download-link" download>
                        Download {key.replace('_', ' ')}
                      </a>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="empty-job">
              <p>Select a job to view its progress.</p>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}
