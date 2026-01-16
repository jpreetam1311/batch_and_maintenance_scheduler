# 🌱 Renewable-Aware Industrial Scheduling  
### Transformer-Based Time-Series Forecasting & Decision Support

> **Applied AI Prototype (Personal Project)**  
> **Purpose:** Demonstrate how time-series forecasting can support energy-aware operational decisions  
> **Status:** Educational / portfolio prototype  
> **Not intended for operational, regulatory, or safety-critical use**

---

## 📌 Project Overview

This project is an **end-to-end AI prototype** that demonstrates how a **Transformer-based time-series model** can support **industrial scheduling decisions** in environments influenced by fluctuating renewable energy availability.

The system forecasts **renewable energy availability for the next 24 hours** at a **15-minute resolution**, then uses those forecasts to recommend:

- ✅ **4-hour batch production windows** during periods of **high renewable availability**
- 🛠️ **4-hour maintenance windows** during periods of **low renewable availability**

Rather than automating operations, the system is intentionally designed as a **decision-support tool**, helping operators understand *when* it may be more effective to run energy-intensive tasks versus schedule downtime.

> **Data Note:**  
> This project is built using **synthetically generated time-series data** for the purpose of prototyping and experimentation.  
>  
> In a real-world deployment, the same pipeline can be connected to **live or streaming data sources** (e.g., APIs providing energy consumption, grid signals, or weather data) without changing the core modeling or scheduling logic.

---

## 🔍 Professional Context

This project is a **personal, independent prototype** inspired by real-world problems I previously worked on in a professional setting.

It is a **clean-room reimplementation**, built entirely from scratch using:
- Synthetic data  
- Simplified assumptions  
- Open-source tools  

No proprietary code, confidential data, or internal systems were used.  
The goal is to demonstrate **applied AI system design and decision-support patterns**, not to replicate any production solution.

---

## 🎯 Problem Framing (Plain Language)

Many industrial activities are:
- Energy-intensive  
- Flexible in timing (within hours, not minutes)  
- Not equally critical at every moment  

At the same time, renewable energy sources such as solar and wind are **intermittent** and vary throughout the day.

This project explores a simple question:

> **If we can forecast renewable availability over the next day, can we use that information to suggest better time blocks for production and maintenance?**

The system does **not** control equipment or enforce schedules.  
It provides **time-based recommendations** that can be reviewed by humans or integrated into planning workflows.

---

## 🧠 System Overview

The prototype follows a clear and minimal pipeline:

### 1. Synthetic Data Generation
- 15-minute time-series data  
- Renewable energy availability (solar-like pattern)  
- Industrial load  
- Ambient temperature  
- Designed to mimic real-world variability  

### 2. Time-Series Forecasting
- A **Transformer Encoder** learns temporal patterns from historical data  
- Uses a fixed lookback window to forecast **renewable availability for the next 24 hours**  
- Outputs a continuous renewable energy estimate (0–100%) for each 15-minute interval  

### 3. Scheduling Recommendation Logic
- The 24-hour forecast is analyzed using **rolling 4-hour windows**  
- Each possible 4-hour block is scored based on average renewable availability  
- The system recommends:
  - **Top-ranked windows** → Batch Production  
  - **Lowest-ranked windows** → Maintenance  
- Windows are selected to be **continuous and non-overlapping**

This reflects how real operational tasks are planned in **blocks of time**, not isolated moments.

---

## 🧠 Why a Transformer?

This project uses a **Transformer Encoder** instead of traditional recurrent models (such as LSTMs) because Transformers:

- Capture temporal relationships using self-attention  
- Handle multivariate time-series data effectively  
- Scale better with longer context windows  

The implementation is intentionally **lightweight and readable**, prioritizing clarity over architectural complexity.

---

## 🧩 Model Architecture (Conceptual)

**Inputs**
- Fixed-length historical sequence (lookback window)  
- Features per timestep:
  - Renewable energy availability  
  - Industrial load  
  - Temperature  

**Core Model**
- Linear feature projection  
- Positional encoding  
- Transformer Encoder layers  

**Output**
- A **24-hour renewable energy forecast**  
- 96 values (one per 15-minute interval)  
- Regression output in percentage terms  

---

## 🗓️ Scheduling Logic (How Recommendations Are Made)

After forecasting renewable availability for the next 24 hours:

1. A rolling average is computed over **4-hour (16-step) windows**  
2. Windows are ranked by average renewable availability  
3. The system selects:
   - **Best windows** → Batch Production  
   - **Worst windows** → Maintenance  
4. Overlapping windows are avoided to keep schedules practical  

This approach is:
- Deterministic  
- Easy to audit  
- Easy to extend with additional constraints later  

---

## 📅 Time Axis Explained (Date & Time)

All charts produced by this project use **real calendar date and clock time** on the x-axis.

- The x-axis label is shown as: **Date and Time (MM-DD HH)**  
- Each point represents a **15-minute interval**  
- The timeline starts at the **first forecasted timestep** and extends **24 hours into the future**

For example:
- `01-10 03` → January 10 at 3:00 AM  
- `01-10 15` → January 10 at 3:00 PM  

This makes the recommended windows easy to map directly to real operational schedules.

---

## 🧩 Product-Oriented Use Cases

Although demonstrated using **synthetic time-series data**, the underlying capability generalizes to a wide range of real-world scenarios, including:

- Energy-aware batch scheduling in industrial or manufacturing environments  
- Maintenance planning aligned with low renewable availability periods  
- Demand-side energy optimization for large facilities  
- Operational planning using grid or carbon-intensity signals  
- Sustainability reporting and carbon-aware decision support  
- AI-assisted operational dashboards for plant or energy managers  

The system acts as a **decision-support layer** that translates energy forecasts into **actionable time-based recommendations**, rather than attempting to directly control or automate operations.

---

## 🔍 Decision-Making Impact

From a **product, analytics, and operations perspective**, this system:

- Helps align energy-intensive tasks with cleaner energy availability  
- Reduces manual analysis of time-series data and forecasts  
- Improves planning confidence by highlighting *continuous* time blocks rather than isolated data points  
- Makes scheduling logic transparent and explainable  
- Supports sustainability goals without disrupting existing workflows  

This aligns with how AI is used in real-world operational platforms:  
**augmenting human decision-making, not replacing it.**

---

## ⚙️ Key Design Constraints & Trade-offs

Several intentional design choices were made to keep the prototype practical and interpretable:

- Uses **synthetic data** to enable rapid prototyping without dependency on external systems  
- Designed so synthetic inputs can be replaced with **real-time or streaming data from APIs**  
- Uses **Transformer-based forecasting** to capture temporal patterns across multiple signals  
- Applies **rolling-window scoring** instead of complex optimization to keep recommendations explainable  
- Prioritizes **continuous scheduling windows** over point-in-time decisions  
- Emphasizes clarity and auditability over predictive sophistication  

These choices reflect common trade-offs in enterprise AI systems, where **trust, simplicity, and interpretability** often matter more than marginal accuracy gains.

---

## 🛠️ Implementation Notes

- Forecasting is performed at **15-minute resolution**  
- Planning horizon covers the **next 24 hours**  
- Scheduling recommendations are generated as **4-hour, non-overlapping windows**  
- Synthetic data can be replaced with **live or streaming data sources** (e.g., energy meters, grid operators, weather APIs)  
- The project is implemented using **three core Python files** for clarity and ease of extension  
- Visualization is included to clearly show the transition from forecast → decision  

---


## ▶️ How to Run (Windows – Command Prompt)

This project is intentionally implemented using **three core Python files** to keep the full pipeline easy to understand end-to-end.

### 1. Create a virtual environment
```cmd
python -m venv .venv
```

### 2. Activate the virtual environment (Command Prompt)
```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies
```cmd
pip install -r requirements.txt
```

### 4. Run the project
```cmd
python main.py
```
