# <div align="center">Event Extraction using T5-base (MAVEN 10 Event Types)<div>

<div align="center">
<a><img alt="Static Badge" src="https://img.shields.io/badge/made_with-Python-blue"></a>
<a><img alt="Static Badge" src="https://img.shields.io/badge/model-T5--base-green"></a>
<a><img alt="Static Badge" src="https://img.shields.io/badge/dataset-MAVEN-orange"></a>
</div>

---

## 🧩 Overview

This project is a **simplified adaptation of COFFEE: A Contrastive Oracle-Free Framework for Event Extraction**,  
redesigned to work with the **MAVEN dataset (10 event types)** using a single **T5-base model**.  

The model performs **event classification** by identifying the event type from a sentence.  
It replaces COFFEE’s multi-model pipeline (Generator + Selector) with one simplified fine-tuning process.

---

## 🔍 Example

| Input Sentence | Output (Predicted Event Type) |
|----------------|-------------------------------|
| The aircraft received fire from an enemy machine gun. | `[Attack]` |
| The Games were deemed successful with effective management. | `[Competition]` |

---

## ⚙️ Project Structure

