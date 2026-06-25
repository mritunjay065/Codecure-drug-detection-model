import React, { useState, useEffect, useCallback, Suspense } from 'react'
import { Canvas } from '@react-three/fiber'
import { motion, AnimatePresence } from 'framer-motion'
import {
  FlaskConical, Shield, Activity, Atom, AlertTriangle,
  CheckCircle, Download, Search, Zap, ChevronDown,
  Beaker, FileText, Sparkles, X,
} from 'lucide-react'
import MoleculeViewer3D from './components/MoleculeViewer3D'
import ChemicalSpace3D from './components/ChemicalSpace3D'
import Navbar from './components/Navbar'
import {
  DNAHelix, FloatingParticles, WireframeMolecule,
  OrbitalRings, HexGrid,
} from './components/SceneElements'

/* ── Example compounds ──────────────────────────────────────── */
const EXAMPLES = [
  { name: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
  { name: 'Caffeine', smiles: 'Cn1c(=O)c2c(ncn2C)n(C)c1=O' },
  { name: 'Doxorubicin', smiles: 'CC(=O)[C@]1(O)Cc2c(O)c3c(c(O)c2[C@@H](O[C@H]2C[C@H](N)[C@H](O)[C@H](C)O2)C1)C(=O)c1c(OC)cccc1C3=O' },
  { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(C(C)C(=O)O)cc1' },
]

/* ── Risk helpers ───────────────────────────────────────────── */
function getRiskColor(risk) {
  switch (risk?.toUpperCase()) {
    case 'LOW': return '#00ff88'
    case 'MODERATE': return '#ffaa22'
    case 'HIGH': return '#ff4466'
    case 'CRITICAL': return '#ff2222'
    default: return '#6a6a88'
  }
}

function getRiskClass(risk) {
  switch (risk?.toUpperCase()) {
    case 'LOW': return 'low'
    case 'MODERATE': return 'moderate'
    case 'HIGH': return 'high'
    case 'CRITICAL': return 'critical'
    default: return 'low'
  }
}

/* ── Property Interpreters ──────────────────────────────────── */
function interpretLogP(v) {
  if (v == null) return { label: '—', color: '#6a6a88' }
  if (v >= -0.4 && v <= 5.6) return { label: 'Drug-like', color: '#00ff88' }
  if (v > 5.6) return { label: 'High lipophilicity', color: '#ffaa22' }
  return { label: 'Very hydrophilic', color: '#4488ff' }
}

function interpretQED(v) {
  if (v == null) return { label: '—', color: '#6a6a88' }
  if (v >= 0.67) return { label: 'Favorable', color: '#00ff88' }
  if (v >= 0.4) return { label: 'Moderate', color: '#ffaa22' }
  return { label: 'Poor', color: '#ff4466' }
}

function interpretSAS(v) {
  if (v == null) return { label: '—', color: '#6a6a88' }
  if (v <= 4) return { label: 'Easy synthesis', color: '#00ff88' }
  if (v <= 6) return { label: 'Moderate', color: '#ffaa22' }
  return { label: 'Hard synthesis', color: '#ff4466' }
}

/* ── Recommendations ────────────────────────────────────────── */
function getRecommendations(risk) {
  switch (risk?.toUpperCase()) {
    case 'LOW':
      return [
        'Compound shows favorable toxicity profile across tested endpoints.',
        'Proceed with standard ADMET profiling and in-vitro validation.',
        'Consider pharmacokinetic studies for lead optimization.',
      ]
    case 'MODERATE':
      return [
        'Some endpoints flagged — review individual predictions carefully.',
        'Perform focused in-vitro assays on flagged toxicity pathways.',
        'Consider structural modifications to mitigate moderate risks.',
      ]
    case 'HIGH': case 'VERY HIGH':
      return [
        'Multiple high-risk endpoints detected — proceed with extreme caution.',
        'Prioritize structural re-design to eliminate toxic moieties.',
        'Consider alternative scaffolds with improved safety profiles.',
      ]
    case 'CRITICAL':
      return [
        'CRITICAL: Severe predicted toxicity across multiple endpoints.',
        'Do NOT advance without significant structural modification.',
        'Evaluate completely alternative chemical series.',
      ]
    default:
      return ['Run a prediction to receive tailored recommendations.']
  }
}

/* ── Report generator ───────────────────────────────────────── */
function downloadHtmlReport(result, smiles) {
  const props = result.molecular_properties || {};
  const endpoints = result.endpoints || [];
  
  // Calculate max probability to choose scale
  const maxProb = endpoints.length > 0 ? Math.max(...endpoints.map(e => e.probability)) : 0;
  const isLowScale = maxProb <= 0.01; // Less than 1%
  
  const ticks = isLowScale 
    ? ['0%', '0.1%', '0.2%', '0.3%', '0.4%', '0.5%', '0.6%', '0.7%', '0.8%', '0.9%', '1%']
    : ['0%', '10%', '20%', '30%', '40%', '50%', '60%', '70%', '80%', '90%', '100%'];
    
  const scaleMax = isLowScale ? 0.01 : 1.0;

  // Choose compound name or truncate SMILES
  let compoundName = 'Custom Compound';
  const matchedExample = EXAMPLES.find(ex => ex.smiles === smiles);
  if (matchedExample) compoundName = matchedExample.name;
  else if (smiles.length > 18) compoundName = smiles.slice(0, 15) + '...';
  else compoundName = smiles;

  // Build the list of endpoint rows
  const endpointRowsHtml = endpoints.map(ep => {
    const pct = ep.probability * 100;
    const barWidth = Math.min(100, (ep.probability / scaleMax) * 100);
    
    // Determine bar color based on risk
    let barColor = '#00ff88'; // Safe (green)
    if (ep.risk === 'MODERATE') barColor = '#ffaa22'; // Borderline (orange)
    else if (ep.risk === 'HIGH' || ep.risk === 'CRITICAL') barColor = '#4488ff'; // Toxic (blue)
    
    return `
      <div class="chart-row">
        <div class="row-label">${ep.name}</div>
        <div class="bar-container">
          <div class="bar-fill" style="width: ${barWidth}%; background-color: ${barColor};"></div>
          <span class="bar-text">${pct.toFixed(pct < 1 ? 2 : 1)}%</span>
        </div>
      </div>
    `;
  }).join('');

  const ticksHtml = ticks.map(t => `<div class="tick-label">${t}</div>`).join('');

  // Values
  const mw = props.molecular_weight != null ? props.molecular_weight.toFixed(2) : 'N/A';
  const logp = props.logP != null ? props.logP.toFixed(2) : 'N/A';
  const qed = props.qed != null ? props.qed.toFixed(2) : 'N/A';
  const sas = props.sas != null ? props.sas.toFixed(2) : 'N/A';
  const hd = props.h_donors != null ? props.h_donors : 'N/A';
  const ha = props.h_acceptors != null ? props.h_acceptors : 'N/A';

  const riskColor = getRiskColor(result.risk_level);
  const confidenceText = result.confidence != null ? (result.confidence * 100).toFixed(1) + '%' : 'N/A';

  const htmlContent = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>CodeCure Drug Toxicity Profile Report</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #08080c;
      color: #d0d0e8;
      margin: 0;
      padding: 40px;
      display: flex;
      justify-content: center;
    }
    .report-card {
      width: 100%;
      max-width: 800px;
      background: #08080c;
    }
    h1 {
      font-size: 24px;
      font-weight: 600;
      color: #ffffff;
      margin-bottom: 25px;
      margin-top: 0;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 30px;
    }
    th, td {
      padding: 12px 0;
      text-align: left;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      font-size: 14px;
    }
    th {
      color: #6a6a88;
      font-weight: 500;
    }
    td {
      color: #ffffff;
    }
    .prop-row:hover {
      background: rgba(255, 255, 255, 0.02);
    }
    .prop-name {
      color: #d0d0e8;
    }
    .prop-val {
      font-weight: bold;
    }
    .legend {
      display: flex;
      gap: 15px;
      margin-bottom: 30px;
      font-size: 11px;
    }
    .legend-item {
      display: flex;
      align-items: center;
      gap: 6px;
      color: #d0d0e8;
    }
    .legend-box {
      width: 12px;
      height: 12px;
      border-radius: 2px;
    }
    .legend-safe { background-color: #00ff88; }
    .legend-borderline { background-color: #ffaa22; }
    .legend-toxic { background-color: #4488ff; }
    
    .chart {
      margin-bottom: 40px;
    }
    .chart-row {
      display: flex;
      align-items: center;
      margin-bottom: 8px;
    }
    .row-label {
      width: 120px;
      font-size: 12px;
      color: #d0d0e8;
      flex-shrink: 0;
    }
    .bar-container {
      flex-grow: 1;
      height: 18px;
      background: rgba(255, 255, 255, 0.03);
      border-radius: 2px;
      position: relative;
      overflow: hidden;
      display: flex;
      align-items: center;
    }
    .bar-fill {
      height: 100%;
      border-radius: 2px 0 0 2px;
      transition: width 0.5s;
    }
    .bar-text {
      position: absolute;
      left: 100%;
      margin-left: -35px;
      font-size: 10px;
      color: #ffffff;
      font-weight: bold;
      z-index: 10;
      white-space: nowrap;
      pointer-events: none;
    }
    .bar-container .bar-text {
      left: 8px;
    }
    .axis-container {
      display: flex;
      margin-left: 120px;
      padding-top: 10px;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      position: relative;
    }
    .axis-ticks {
      display: flex;
      justify-content: space-between;
      width: 100%;
    }
    .tick-label {
      font-size: 11px;
      color: #6a6a88;
      position: relative;
      text-align: center;
      width: 30px;
    }
    .footer-summary {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      padding-top: 25px;
      margin-top: 30px;
    }
    .summary-item {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .summary-title {
      font-size: 11px;
      color: #6a6a88;
      text-transform: uppercase;
      letter-spacing: 0.8px;
    }
    .summary-val {
      font-size: 18px;
      font-weight: 500;
      color: #ffffff;
    }
    
    @media print {
      body {
        background-color: #08080c !important;
        color: #d0d0e8 !important;
        padding: 0;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }
      h1, td, th, .summary-val {
        color: #ffffff !important;
      }
      .legend-item, .row-label, .tick-label, .summary-title {
        color: #d0d0e8 !important;
      }
      th, td, .axis-container, .footer-summary {
        border-color: rgba(255, 255, 255, 0.1) !important;
      }
      .bar-container {
        background: rgba(255, 255, 255, 0.03) !important;
      }
    }
  </style>
</head>
<body>
  <div class="report-card">
    <h1>Drug Toxicity Profile</h1>
    
    <table>
      <thead>
        <tr>
          <th style="width: 50%;">Property</th>
          <th style="width: 50%;">Value</th>
        </tr>
      </thead>
      <tbody>
        <tr class="prop-row">
          <td class="prop-name">Mol. Weight</td>
          <td class="prop-val">${mw} g/mol</td>
        </tr>
        <tr class="prop-row">
          <td class="prop-name">Lipophilicity</td>
          <td class="prop-val">${logp} log10</td>
        </tr>
        <tr class="prop-row">
          <td class="prop-name">Drug-likeness</td>
          <td class="prop-val">${qed} 0-1</td>
        </tr>
        <tr class="prop-row">
          <td class="prop-name">Synth. Easy</td>
          <td class="prop-val">${sas} 1-10</td>
        </tr>
        <tr class="prop-row">
          <td class="prop-name">H-Donors</td>
          <td class="prop-val">${hd} count</td>
        </tr>
        <tr class="prop-row">
          <td class="prop-name">H-Acceptors</td>
          <td class="prop-val">${ha} count</td>
        </tr>
      </tbody>
    </table>
    
    <div class="legend">
      <div class="legend-item">
        <div class="legend-box legend-safe"></div>
        <span>Safe</span>
      </div>
      <div class="legend-item">
        <div class="legend-box legend-borderline"></div>
        <span>Borderline</span>
      </div>
      <div class="legend-item">
        <div class="legend-box legend-borderline"></div>
        <span>Borderline</span>
      </div>
      <div class="legend-item">
        <div class="legend-box legend-toxic"></div>
        <span>Toxic</span>
      </div>
    </div>
    
    <div class="chart">
      ${endpointRowsHtml}
      <div class="axis-container">
        <div class="axis-ticks">
          ${ticksHtml}
        </div>
      </div>
    </div>
    
    <div class="footer-summary">
      <div class="summary-item">
        <div class="summary-title">Compound</div>
        <div class="summary-val">${compoundName}</div>
      </div>
      <div class="summary-item">
        <div class="summary-title">Risk</div>
        <div class="summary-val" style="color: ${riskColor} !important;">${result.risk_level || 'UNKNOWN'}</div>
      </div>
      <div class="summary-item">
        <div class="summary-title">Confidence</div>
        <div class="summary-val">${confidenceText}</div>
      </div>
    </div>
  </div>
  <script>
    window.onload = function() {
      setTimeout(function() {
        window.print();
      }, 500);
    }
  </script>
</body>
</html>`;

  const win = window.open('', '_blank');
  if (win) {
    win.document.write(htmlContent);
    win.document.close();
  } else {
    const blob = new Blob([htmlContent], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `codecure-${compoundName.toLowerCase()}-report.html`;
    a.click();
    URL.revokeObjectURL(url);
  }
}

/* ── Animations ─────────────────────────────────────────────── */
const fadeUp = {
  initial: { opacity: 0, y: 30 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -15 },
}

/* ═══════════════════════════════════════════════════════════════
   MAIN APP
   ═══════════════════════════════════════════════════════════════ */
export default function App() {
  const [smiles, setSmiles] = useState('CC(=O)Oc1ccccc1C(=O)O')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [chemSpace, setChemSpace] = useState([])
  const [showXai, setShowXai] = useState(false)

  useEffect(() => {
    fetch('/api/chemical-space')
      .then(r => r.json())
      .then(d => setChemSpace(d.points || d || []))
      .catch(() => {})
  }, [])

  const handleSubmit = useCallback(async (e) => {
    e.preventDefault()
    if (!smiles.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    setShowXai(false)
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ smiles: smiles.trim() }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.error || `Server error (${res.status})`)
      }
      setResult(await res.json())
      // Scroll to analyze section to show results
      setTimeout(() => {
        const el = document.getElementById('analyze');
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 300);
    } catch (err) {
      setError(err.message || 'Prediction failed')
    } finally {
      setLoading(false)
    }
  }, [smiles])

  const props = result?.molecular_properties || {}
  const queryPoint = props.logP != null ? { x: props.logP, y: props.qed, z: props.sas } : null
  const sortedEndpoints = result?.endpoints
    ? [...result.endpoints].sort((a, b) => b.probability - a.probability)
    : []

  const handleScrollTo = (id) => {
    const el = document.getElementById(id)
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  return (
    <>
      <Navbar />

      {/* ── Fixed 3D Background ── */}
      <div className="scene-bg">
        <Canvas camera={{ position: [0, 0, 15], fov: 60 }} gl={{ antialias: true, alpha: true }}>
          <color attach="background" args={['#030308']} />
          <ambientLight intensity={0.15} />
          <Suspense fallback={null}>
            <FloatingParticles count={400} />
            <DNAHelix count={80} radius={5} height={20} />
            <WireframeMolecule position={[-8, 3, -5]} scale={0.8} />
            <WireframeMolecule position={[9, -4, -8]} scale={0.6} />
            <OrbitalRings position={[0, 0, -3]} />
            <HexGrid />
          </Suspense>
        </Canvas>
      </div>

      {/* ── Scrollable Content ── */}
      <div className="scroll-content">

        {/* ══ HERO SECTION ══ */}
        <section id="hero" className="hero">
          <motion.div
            className="hero-badge"
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.3 }}
          >
            <Sparkles size={12} /> AI-Powered Drug Screening
          </motion.div>

          <motion.h1
            initial={{ opacity: 0, y: 40 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.5, duration: 0.8 }}
          >
            CodeCure
          </motion.h1>

          <motion.p
            className="hero-sub"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.7, duration: 0.6 }}
          >
            Screen compounds across <strong>12 Tox21 endpoints</strong> with
            deep learning. Visualize molecular structures in <strong>interactive 3D</strong> and
            explore chemical space in real time.
          </motion.p>

          <motion.div
            className="hero-actions"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.9, duration: 0.6 }}
            style={{ display: 'flex', gap: '1rem', zIndex: 2 }}
          >
            <button className="btn-secondary btn-primary-xai" onClick={() => handleScrollTo('analyze')} style={{ background: 'var(--accent-dim)', color: 'var(--accent)', borderColor: 'var(--accent)' }}>
              Start Analysis
            </button>
            <button className="btn-secondary" onClick={() => handleScrollTo('about')}>
              Learn More
            </button>
          </motion.div>

          {!result && !loading && (
            <motion.div
              className="scroll-hint"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 1.5 }}
            >
              <span>Scroll down or enter compound</span>
              <div className="arrow" />
            </motion.div>
          )}
        </section>

        {/* ══ ABOUT SECTION ══ */}
        <section id="about" className="section-about">
          <motion.div 
            className="section-container"
            initial="initial"
            whileInView="animate"
            viewport={{ once: true, margin: "-100px" }}
            variants={fadeUp}
          >
            <div className="section-badge"><Beaker size={12} /> The Mission</div>
            <h2 className="section-title">Accelerating Drug Discovery</h2>
            <p className="section-desc">
              Traditional drug screening takes years and millions of dollars. CodeCure leverages state-of-the-art 
              machine learning pipelines to predict toxicity profile, nuclear receptor interactions, and cell stress responses 
              in seconds.
            </p>
            <div className="about-grid">
              <div className="glass card-about">
                <h3>🔬 Advanced RDKit Integration</h3>
                <p>Generates high-fidelity 3D molecular conformers using ETKDGv3 and MMFF94 force field optimization.</p>
              </div>
              <div className="glass card-about">
                <h3>⚡ Dual ML Architecture</h3>
                <p>Ensembles LightGBM and XGBoost models trained on 10,000+ compounds across 12 critical Tox21 endpoints.</p>
              </div>
              <div className="glass card-about">
                <h3>🧠 Explainable AI (XAI)</h3>
                <p>Computes SHAP feature importance values and DiCE counterfactuals to show EXACTLY why a molecule is toxic.</p>
              </div>
            </div>
          </motion.div>
        </section>

        {/* ══ FEATURES SECTION ══ */}
        <section id="features" className="section-features">
          <motion.div 
            className="section-container"
            initial="initial"
            whileInView="animate"
            viewport={{ once: true, margin: "-100px" }}
            variants={fadeUp}
          >
            <div className="section-badge"><Zap size={12} /> Capabilities</div>
            <h2 className="section-title">State-of-the-Art Features</h2>
            <p className="section-desc">
              From atom-level 3D renderers to high-dimensional scatter plots, inspect compounds through multi-dimensional viewpoints.
            </p>
            <div className="features-grid">
              <div className="glass feature-item">
                <Atom size={24} className="feature-icon" />
                <h4>Interactive 3D Conformer</h4>
                <p>Rotate, zoom, and inspect molecular structures with auto-color CPK atom nodes and bond orders in real-time 3D.</p>
              </div>
              <div className="glass feature-item">
                <Activity size={24} className="feature-icon" />
                <h4>Chemical Space Mapping</h4>
                <p>Compare your query compound against a reference set of 250,000 ZINC drugs in a 3D scatter plot of LogP, QED, and SAS.</p>
              </div>
              <div className="glass feature-item">
                <Shield size={24} className="feature-icon" />
                <h4>Nuclear Receptor Assays</h4>
                <p>Predict binding to AR, ER, PPAR-gamma, Aromatase, and stress response pathways like p53, HSE, and ATAD5.</p>
              </div>
              <div className="glass feature-item">
                <Sparkles size={24} className="feature-icon" />
                <h4>Counterfactual Design</h4>
                <p>Receive explicit molecular modification recommendations to achieve safe toxicity levels (&lt;50% risk).</p>
              </div>
            </div>
          </motion.div>
        </section>

        {/* ══ HOW IT WORKS SECTION ══ */}
        <section id="how-it-works" className="section-how">
          <motion.div 
            className="section-container"
            initial="initial"
            whileInView="animate"
            viewport={{ once: true, margin: "-100px" }}
            variants={fadeUp}
          >
            <div className="section-badge"><FileText size={12} /> Workflow</div>
            <h2 className="section-title">How It Works</h2>
            <p className="section-desc">
              Understand the pipeline step-by-step from raw notation to structural recommendations.
            </p>
            <div className="how-steps">
              <div className="how-step">
                <div className="step-num">01</div>
                <h4>Input Compound</h4>
                <p>Paste a SMILES notation or choose one of our built-in examples (like Ibuprofen or Aspirin) to get started.</p>
              </div>
              <div className="how-step">
                <div className="step-num">02</div>
                <h4>Run ML Inference</h4>
                <p>Our dual-tree ensemble processes the molecule's topological fingerprint and molecular descriptors.</p>
              </div>
              <div className="how-step">
                <div className="step-num">03</div>
                <h4>XAI & Conformer Gen</h4>
                <p>RDKit builds the 3D conformer, while the SHAP and DiCE engines generate human-explainable reports.</p>
              </div>
            </div>
          </motion.div>
        </section>

        {/* ══ ANALYZE SECTION ══ */}
        <section id="analyze" className="section-about" style={{ padding: '6rem 2rem 2rem' }}>
          <div className="section-container" style={{ gap: '2rem' }}>
            <div className="section-badge"><FlaskConical size={12} /> Analysis Engine</div>
            <h2 className="section-title">Screen Compound</h2>

            {/* ── Input Panel ── */}
            <motion.div
              className="glass input-panel"
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6 }}
              style={{ textAlign: 'left' }}
            >
              <div className="panel-title">
                <FlaskConical size={14} /> Enter SMILES Notation
              </div>

              <form onSubmit={handleSubmit}>
                <input
                  className="smiles-input"
                  value={smiles}
                  onChange={e => setSmiles(e.target.value)}
                  placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O"
                  spellCheck={false}
                  autoComplete="off"
                />

                <div className="quick-picks">
                  {EXAMPLES.map(ex => (
                    <button
                      key={ex.name}
                      type="button"
                      className="pick-btn"
                      onClick={() => setSmiles(ex.smiles)}
                    >
                      {ex.name}
                    </button>
                  ))}
                </div>

                <button
                  type="submit"
                  className="btn-analyze"
                  disabled={loading || !smiles.trim()}
                  style={{ width: '100%', marginTop: '1.5rem', display: 'flex', justifyContent: 'center', alignItems: 'center', gap: '8px', padding: '14px', borderRadius: '12px', background: 'linear-gradient(90deg, #00ff88, #00ddff)', color: '#030308', border: 'none', fontWeight: 'bold', cursor: 'pointer', transition: 'all 0.3s' }}
                >
                  {loading ? (
                    <><div className="spinner" /> Analyzing Molecule...</>
                  ) : (
                    <><Search size={16} /> Analyze Toxicity</>
                  )}
                </button>
              </form>
            </motion.div>

            {/* ══ ERROR ══ */}
            <AnimatePresence>
              {error && (
                <motion.div
                  className="error-box"
                  style={{ margin: '0 auto' }}
                  {...fadeUp}
                >
                  <AlertTriangle size={14} style={{ marginRight: 8, verticalAlign: 'middle' }} />
                  {error}
                </motion.div>
              )}
            </AnimatePresence>

            {/* ══ RESULTS ══ */}
            <AnimatePresence>
              {result && (
                <motion.div
                  className="results"
                  initial={{ opacity: 0, y: 30 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -30 }}
                  transition={{ duration: 0.5 }}
                  style={{ width: '100%', textAlign: 'left' }}
                >
                  {/* ── Risk Banner ── */}
                  <motion.div
                    className="glass risk-banner"
                    style={{ '--risk-color': getRiskColor(result.risk_level), marginBottom: '2rem', padding: '1.5rem 2rem', borderLeft: '4px solid var(--risk-color)' }}
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ duration: 0.5 }}
                  >
                    <div
                      className="risk-level-text"
                      style={{ color: getRiskColor(result.risk_level), fontSize: '1.8rem', fontWeight: '800', letterSpacing: '-1.5px', textTransform: 'uppercase' }}
                    >
                      {result.risk_level || 'UNKNOWN'} RISK
                    </div>
                    <div className="risk-confidence" style={{ marginTop: '0.4rem', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                      Confidence: <strong style={{ color: 'var(--text-bright)' }}>
                        {result.confidence != null ? (result.confidence * 100).toFixed(1) + '%' : 'N/A'}
                      </strong>
                      {' · '}{sortedEndpoints.length} endpoints analyzed
                    </div>
                    {result.demo_mode && (
                      <div className="demo-badge" style={{ display: 'inline-block', marginTop: '0.8rem', fontSize: '0.65rem', background: 'rgba(255, 255, 255, 0.05)', color: 'var(--text-muted)', padding: '4px 10px', borderRadius: '4px', border: '1px solid rgba(255, 255, 255, 0.08)' }}>Demo Mode — ML models simulated</div>
                    )}
                  </motion.div>

                  {/* ── 3D Viewers ── */}
                  <motion.div
                    className="viewers-grid"
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.2 }}
                    style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem', marginBottom: '2rem' }}
                  >
                    <div className="glass viewer-panel" style={{ padding: '1.5rem', minHeight: '380px', display: 'flex', flexDirection: 'column' }}>
                      <div className="viewer-label" style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '1px', color: 'var(--text-muted)', marginBottom: '1rem' }}>
                        <Atom size={14} style={{ color: 'var(--accent)' }} /> 3D Molecular Structure
                      </div>
                      <div style={{ flexGrow: 1, position: 'relative' }}>
                        <MoleculeViewer3D conformer={result.conformer_3d || result.conformer} />
                      </div>
                    </div>

                    <div className="glass viewer-panel" style={{ padding: '1.5rem', minHeight: '380px', display: 'flex', flexDirection: 'column' }}>
                      <div className="viewer-label" style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '1px', color: 'var(--text-muted)', marginBottom: '1rem' }}>
                        <Activity size={14} style={{ color: 'var(--accent)' }} /> Chemical Space
                      </div>
                      <div style={{ flexGrow: 1, position: 'relative' }}>
                        <ChemicalSpace3D referencePoints={chemSpace} queryPoint={queryPoint} />
                      </div>
                    </div>
                  </motion.div>

                  {/* ── Molecular Properties ── */}
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.3 }}
                    style={{ marginBottom: '2rem' }}
                  >
                    <div className="section-header" style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '1.2rem' }}>
                      <Beaker size={20} style={{ color: 'var(--accent)' }} />
                      <h2 style={{ fontSize: '1.35rem', fontWeight: '750', letterSpacing: '-0.8px', color: 'var(--text-bright)' }}>Molecular Properties</h2>
                    </div>

                    <div className="props-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(170px, 1fr))', gap: '1rem' }}>
                      {[
                        { key: 'logP', label: 'LogP', val: props.logP, interp: interpretLogP(props.logP) },
                        { key: 'qed', label: 'QED', val: props.qed, interp: interpretQED(props.qed) },
                        { key: 'sas', label: 'SAS', val: props.sas, interp: interpretSAS(props.sas) },
                        { key: 'mw', label: 'Mol Weight', val: props.molecular_weight, interp: { label: 'g/mol', color: '#4488ff' } },
                        { key: 'hd', label: 'H-Donors', val: props.h_donors, interp: { label: 'count', color: '#aa55ff' } },
                        { key: 'ha', label: 'H-Acceptors', val: props.h_acceptors, interp: { label: 'count', color: '#aa55ff' } },
                      ].map(p => (
                        <div key={p.key} className="glass prop-card" style={{ padding: '1.2rem' }}>
                          <div className="prop-label">{p.label}</div>
                          <div className="prop-value" style={{ color: p.interp.color, fontSize: '1.5rem', fontWeight: 'bold', margin: '0.3rem 0' }}>
                            {p.val != null ? (typeof p.val === 'number' ? p.val.toFixed(2) : p.val) : '—'}
                          </div>
                          <div className="prop-interp" style={{ color: p.interp.color, fontSize: '0.75rem', fontWeight: '500' }}>
                            {p.interp.label}
                          </div>
                        </div>
                      ))}
                    </div>
                  </motion.div>

                  {/* ── Endpoint Predictions ── */}
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.4 }}
                    style={{ marginBottom: '2rem' }}
                  >
                    <div className="section-header" style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '1.2rem' }}>
                      <Shield size={20} style={{ color: 'var(--accent)' }} />
                      <h2 style={{ fontSize: '1.35rem', fontWeight: '750', letterSpacing: '-0.8px', color: 'var(--text-bright)' }}>Tox21 Endpoint Predictions</h2>
                    </div>

                    <div className="endpoints-grid">
                      {sortedEndpoints.map((ep, i) => {
                        const color = getRiskColor(ep.risk)
                        return (
                          <motion.div
                            key={ep.name}
                            className="glass endpoint-card"
                            style={{ '--ep-color': color }}
                            initial={{ opacity: 0, x: -20 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: 0.2 + i * 0.04 }}
                          >
                            <div className="ep-header">
                              <span className="ep-name">{ep.name}</span>
                              <span className={`risk-tag ${getRiskClass(ep.risk)}`}>
                                {ep.risk}
                              </span>
                            </div>
                            <div className="prob-bar-track">
                              <div
                                className="prob-bar-fill"
                                style={{
                                  width: `${(ep.probability * 100).toFixed(0)}%`,
                                  background: `linear-gradient(90deg, ${color}88, ${color})`,
                                }}
                              />
                            </div>
                            <div className="prob-value">
                              {(ep.probability * 100).toFixed(2)}% probability
                            </div>
                          </motion.div>
                        )
                      })}
                    </div>
                  </motion.div>

                  {/* ── Recommendations ── */}
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.5 }}
                    style={{ marginBottom: '2rem' }}
                  >
                    <div className="section-header" style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '1.2rem' }}>
                      <FileText size={20} style={{ color: 'var(--accent)' }} />
                      <h2 style={{ fontSize: '1.35rem', fontWeight: '750', letterSpacing: '-0.8px', color: 'var(--text-bright)' }}>Recommendations</h2>
                    </div>

                    <div className="glass recs-panel">
                      <ul>
                        {getRecommendations(result.risk_level).map((rec, i) => (
                          <li key={i}>{rec}</li>
                        ))}
                      </ul>
                    </div>
                  </motion.div>

                  {/* ── Action Buttons ── */}
                  <div className="action-row" style={{ display: 'flex', gap: '1rem', marginTop: '2rem' }}>
                    <button
                      className="btn-secondary btn-primary-xai"
                      onClick={() => setShowXai(true)}
                      style={{ background: 'var(--accent-dim)', color: 'var(--accent)', borderColor: 'var(--accent)' }}
                    >
                      <Sparkles size={14} /> View Analysis
                    </button>
                    <button
                      className="btn-secondary"
                      onClick={() => downloadHtmlReport(result, smiles)}
                    >
                      <Download size={14} /> Download Report
                    </button>
                    <button
                      className="btn-secondary"
                      onClick={() => {
                        setResult(null)
                        setShowXai(false)
                        handleScrollTo('analyze')
                      }}
                    >
                      <FlaskConical size={14} /> New Analysis
                    </button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </section>

        {/* ── Footer ── */}
        <footer className="footer">
          <span>CodeCure</span> — AI-powered drug toxicity screening
          · Built with React, Three.js & Deep Learning
        </footer>
      </div>

      {/* ── XAI Analysis Modal Overlay ── */}
      <AnimatePresence>
        {showXai && result && result.xai_analysis && (
          <motion.div 
            className="modal-overlay" 
            onClick={() => setShowXai(false)}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <motion.div 
              className="glass modal-content" 
              onClick={e => e.stopPropagation()}
              initial={{ scale: 0.9, y: 30, opacity: 0 }}
              animate={{ scale: 1, y: 0, opacity: 1 }}
              exit={{ scale: 0.9, y: 30, opacity: 0 }}
              transition={{ type: 'spring', damping: 25, stiffness: 350 }}
            >
              <button className="modal-close-btn" onClick={() => setShowXai(false)}>
                <X size={16} />
              </button>
              
              <div className="xai-title">
                <Sparkles className="xai-title-icon" size={24} />
                <span>── EXPLAINABLE AI (XAI) ANALYSIS ──</span>
              </div>
              
              <div className="xai-grid">
                <div>
                  <h3 className="xai-section-title">[1] Structural Alerts (Rule-Based):</h3>
                  <ul className="xai-item-text xai-item-bullet" style={{ listStyleType: 'none', paddingLeft: 0, display: 'flex', flexDirection: 'column', gap: '0.8rem' }}>
                    {result.xai_analysis.structural_alerts.map((alert, idx) => (
                      <li key={idx} style={{ padding: '0.8rem 1rem', background: 'rgba(255, 68, 102, 0.05)', border: '1px solid rgba(255, 68, 102, 0.15)', borderRadius: '8px' }}>
                        <div style={{ color: 'var(--danger)', fontWeight: 'bold', fontSize: '0.85rem' }}>• ALERT: {alert.alert}</div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: '0.2rem' }}>• MATCH: {alert.match}</div>
                      </li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h3 className="xai-section-title">[2] SHAP Global / LIME Local Features:</h3>
                  <ul className="xai-item-text xai-item-bullet" style={{ listStyleType: 'none', paddingLeft: 0, display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                    {result.xai_analysis.shap_features.map((feat, idx) => (
                      <li key={idx} style={{ padding: '0.8rem 1rem', background: 'rgba(0, 255, 136, 0.03)', border: '1px solid rgba(0, 255, 136, 0.1)', borderRadius: '8px', color: 'var(--text-bright)' }}>
                        • {feat.feature}
                      </li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h3 className="xai-section-title">[3] DiCE Counterfactual Suggestion:</h3>
                  <ul className="xai-item-text xai-item-bullet" style={{ listStyleType: 'none', paddingLeft: 0, display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                    {result.xai_analysis.dice_suggestions.map((sug, idx) => (
                      <li key={idx} style={{ padding: '0.8rem 1rem', background: 'rgba(170, 85, 255, 0.05)', border: '1px solid rgba(170, 85, 255, 0.15)', borderRadius: '8px' }}>
                        <div style={{ color: 'var(--purple)', fontWeight: 'bold', fontSize: '0.85rem' }}>• {sug.goal}</div>
                        <div style={{ color: 'var(--text)', fontSize: '0.85rem', marginTop: '0.2rem' }}>{sug.suggestion}</div>
                      </li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h3 className="xai-section-title">[4] In-Depth Safety Report Summary:</h3>
                  <div className="xai-report-grid">
                    <div className="xai-report-card">
                      <div className="xai-card-title">Structure</div>
                      <div className="xai-card-val">{result.xai_analysis.in_depth.structure}</div>
                    </div>
                    <div className="xai-report-card">
                      <div className="xai-card-title">Problem</div>
                      <div className="xai-card-val">{result.xai_analysis.in_depth.problem}</div>
                    </div>
                    <div className="xai-report-card">
                      <div className="xai-card-title">Risk</div>
                      <div className="xai-card-val">{result.xai_analysis.in_depth.risk}</div>
                    </div>
                    <div className="xai-report-card">
                      <div className="xai-card-title">Recommendation</div>
                      <div className="xai-card-val">{result.xai_analysis.in_depth.recommendation}</div>
                    </div>
                    <div className="xai-report-card">
                      <div className="xai-card-title">Solution</div>
                      <div className="xai-card-val">{result.xai_analysis.in_depth.solution}</div>
                    </div>
                    <div className="xai-report-card">
                      <div className="xai-card-title">Suggestion</div>
                      <div className="xai-card-val">{result.xai_analysis.in_depth.suggestion}</div>
                    </div>
                  </div>
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
