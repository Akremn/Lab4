import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import csv
import os

# optional pandas for Excel export
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except Exception:
    PANDAS_AVAILABLE = False

# ---------- Helper math ----------
def fit_model_coeffs(values):
    
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 3:
        raise ValueError("Потрібно принаймні 3 значення для навчання моделі.")
    X_rows = []
    y = []
    # Build for i from 1 to n-2: using F_{i} (Fn) = values[i], F_{i-1} (Fn-1) = values[i-1], target = values[i+1]
    for i in range(1, n - 1):
        Fn = values[i]
        Fnm1 = values[i - 1]
        X_rows.append([1.0, Fn, Fnm1, Fn * Fnm1])
        y.append(values[i + 1])
    X = np.array(X_rows)
    y = np.array(y)
    # least squares
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coeffs  # a0,a1,a2,a3

def predict_sequence(coeffs, values):
   
    n = len(values)
    preds = [None] * n
    a0, a1, a2, a3 = coeffs
    for i in range(1, n - 1):
        Fn = values[i]
        Fnm1 = values[i - 1]
        preds[i + 1 - 0]  # dummy
        yhat = a0 + a1 * Fn + a2 * Fnm1 + a3 * Fn * Fnm1
        preds[i + 1] = yhat  # prediction for index i+1
    return preds

def rmse(actual, predicted):
    arr_act = np.array([a for a, p in zip(actual, predicted) if (p is not None)])
    arr_pred = np.array([p for p in predicted if p is not None])
    if len(arr_act) == 0:
        return None
    return float(np.sqrt(np.mean((arr_act - arr_pred) ** 2)))

def compute_horizon(values, rel_error_threshold=0.1):
    n = len(values)
    if n < 3:
        return 0
    max_H = 0
    for H in range(1, n - 1):
        ok = True
        for k in range(H):
            train_count = n - H + k  # number of points to train on
            if train_count < 3:
                ok = False
                break
            train_vals = values[:train_count]
            try:
                coeffs = fit_model_coeffs(train_vals)
            except Exception:
                ok = False
                break
            # predict next point index = train_count (0-based), must exist in values
            target_index = train_count
            if target_index >= n:
                ok = False
                break
            Fn = train_vals[-1]
            Fnm1 = train_vals[-2]
            yhat = coeffs[0] + coeffs[1] * Fn + coeffs[2] * Fnm1 + coeffs[3] * Fn * Fnm1
            actual = values[target_index]
            # use relative error: |yhat-actual|/max(|actual|,eps)
            denom = max(abs(actual), 1e-9)
            rel_err = abs(yhat - actual) / denom
            if rel_err > rel_error_threshold:
                ok = False
                break
        if ok:
            max_H = H
        else:
            break
    return max_H

# ---------- GUI ----------
class KGApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Колмогорова–Габор прогнозуючий фільтр — Лабораторна №4")
        self.geometry("1100x700")
        self.values = []  # list of floats
        self.coeffs = None
        self.create_widgets()

    def create_widgets(self):
        # Left control frame
        ctrl = tk.Frame(self)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        # Data input
        tk.Label(ctrl, text="Вхідні дані (через коми або новий рядок)").pack(anchor="w")
        self.input_text = tk.Text(ctrl, width=30, height=8)
        self.input_text.pack()
        tk.Button(ctrl, text="Завантажити з файлу (CSV/TXT)", command=self.load_from_file).pack(fill=tk.X, pady=4)
        tk.Button(ctrl, text="Зчитати/Оновити дані", command=self.read_input_text).pack(fill=tk.X, pady=4)
        tk.Button(ctrl, text="Очистити дані", command=self.clear_data).pack(fill=tk.X, pady=4)

        # single add
        tk.Label(ctrl, text="Додати одне значення").pack(anchor="w", pady=(8,0))
        single_frame = tk.Frame(ctrl)
        single_frame.pack(fill=tk.X)
        self.single_entry = tk.Entry(single_frame)
        self.single_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(single_frame, text="Додати", command=self.add_single_value).pack(side=tk.RIGHT)

        # Model buttons
        tk.Label(ctrl, text="Модель і прогноз").pack(anchor="w", pady=(8,0))
        tk.Button(ctrl, text="Знайти прогнозуючу модель", command=self.find_model).pack(fill=tk.X, pady=2)
        tk.Button(ctrl, text="Побудувати графік", command=self.plot_results).pack(fill=tk.X, pady=2)
        tk.Button(ctrl, text="Експорт таблиці (CSV / Excel)", command=self.export_table).pack(fill=tk.X, pady=2)

        # Horizon controls
        tk.Label(ctrl, text="Параметри горизонту прогнозування").pack(anchor="w", pady=(8,0))
        horizon_frame = tk.Frame(ctrl)
        horizon_frame.pack(fill=tk.X)
        tk.Label(horizon_frame, text="Доп. відносна похибка (видах, напр. 0.1 =10%)").pack(anchor="w")
        self.rel_err_entry = tk.Entry(horizon_frame)
        self.rel_err_entry.insert(0, "0.1")
        self.rel_err_entry.pack(fill=tk.X)
        tk.Button(horizon_frame, text="Визначити горизонт", command=self.on_compute_horizon).pack(fill=tk.X, pady=4)

        # Right: display & table & plot
        right = tk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=6, pady=6)

        # top: treeview table for data and predictions
        self.tree = ttk.Treeview(right, columns=("idx", "actual", "predicted", "error"), show="headings")
        self.tree.heading("idx", text="№")
        self.tree.heading("actual", text="Дійсне")
        self.tree.heading("predicted", text="Спрогнозоване")
        self.tree.heading("error", text="Похибка")
        self.tree.column("idx", width=40, anchor="center")
        self.tree.column("actual", width=100, anchor="center")
        self.tree.column("predicted", width=120, anchor="center")
        self.tree.column("error", width=120, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=False)

        # coefficients & metrics display
        stats = tk.Frame(right)
        stats.pack(fill=tk.X, pady=6)
        self.coeff_label = tk.Label(stats, text="Коефіцієнти: -")
        self.coeff_label.pack(anchor="w")
        self.metrics_label = tk.Label(stats, text="RMSE: -")
        self.metrics_label.pack(anchor="w")
        self.horizon_label = tk.Label(stats, text="Горизонт прогнозування: -")
        self.horizon_label.pack(anchor="w")

        # matplotlib figure
        fig_frame = tk.Frame(right)
        fig_frame.pack(fill=tk.BOTH, expand=True)
        self.fig, self.ax = plt.subplots(figsize=(6,4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=fig_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ---------- actions ----------
    def load_from_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV/TXT","*.csv;*.txt"),("All files","*.*")])
        if not path:
            return
        vals = []
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext in (".csv", ".txt"):
                with open(path, newline='', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    for row in reader:
                        for cell in row:
                            cell = cell.strip()
                            if cell == "":
                                continue
                            try:
                                vals.append(float(cell))
                            except:
                                # try replacing comma
                                try:
                                    vals.append(float(cell.replace(",", ".")))
                                except:
                                    pass
            else:
                messagebox.showerror("Файл", "Невідомий тип файлу.")
                return
        except Exception as e:
            messagebox.showerror("Помилка завантаження", str(e))
            return
        self.values = vals
        self.refresh_views()
        messagebox.showinfo("OK", f"Завантажено {len(vals)} значень.")

    def read_input_text(self):
        txt = self.input_text.get("1.0", tk.END).strip()
        if not txt:
            messagebox.showwarning("Вхідні дані", "Поле вводу порожнє.")
            return
        parts = []
        # split by commas or newlines
        for line in txt.splitlines():
            for cell in line.split(","):
                s = cell.strip()
                if s:
                    parts.append(s)
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except:
                try:
                    vals.append(float(p.replace(",", ".")))
                except Exception:
                    messagebox.showwarning("Парсинг", f"Не вдалося розпізнати число: {p}")
        self.values = vals
        self.refresh_views()

    def clear_data(self):
        self.values = []
        self.coeffs = None
        self.refresh_views()

    def add_single_value(self):
        txt = self.single_entry.get().strip()
        if not txt:
            return
        try:
            v = float(txt)
        except:
            try:
                v = float(txt.replace(",", "."))
            except Exception:
                messagebox.showerror("Помилка", "Не вірне число.")
                return
        self.values.append(v)
        self.single_entry.delete(0, tk.END)
        self.refresh_views()

    def find_model(self):
        if len(self.values) < 3:
            messagebox.showerror("Помилка", "Потрібно мінімум 3 значення для навчання.")
            return
        try:
            coeffs = fit_model_coeffs(self.values)
        except Exception as e:
            messagebox.showerror("Помилка", str(e))
            return
        self.coeffs = coeffs
        a0,a1,a2,a3 = coeffs
        self.coeff_label.config(text=f"Коефіцієнти: a0={a0:.6g}, a1={a1:.6g}, a2={a2:.6g}, a3={a3:.6g}")
        # compute predictions and RMSE
        preds = predict_sequence(coeffs, self.values)
        current_rmse = rmse(self.values, preds)
        if current_rmse is not None:
            self.metrics_label.config(text=f"RMSE: {current_rmse:.6g}")
        else:
            self.metrics_label.config(text="RMSE: -")
        # refresh table
        self.populate_table(self.values, preds)

    def populate_table(self, values, preds):
        # clear
        for r in self.tree.get_children():
            self.tree.delete(r)
        for i, val in enumerate(values):
            pred = preds[i] if preds is not None else None
            err = None if (pred is None) else pred - val
            pred_str = "-" if pred is None else f"{pred:.6f}"
            err_str = "-" if err is None else f"{err:.6f}"
            self.tree.insert("", "end", values=(i+1, f"{val:.6f}", pred_str, err_str))

    def refresh_views(self):
        # Fill tree with actual values only
        for r in self.tree.get_children():
            self.tree.delete(r)
        for i, val in enumerate(self.values):
            self.tree.insert("", "end", values=(i+1, f"{val:.6f}", "-", "-"))
        # clear metrics
        self.coeff_label.config(text="Коефіцієнти: -")
        self.metrics_label.config(text="RMSE: -")
        self.horizon_label.config(text="Горизонт прогнозування: -")
        # clear plot
        self.ax.clear()
        self.canvas.draw()

    def plot_results(self):
        if not self.values:
            messagebox.showwarning("Графік", "Немає даних для побудови графіка.")
            return
        if self.coeffs is None:
            # try compute
            try:
                self.coeffs = fit_model_coeffs(self.values)
            except Exception as e:
                messagebox.showerror("Помилка", str(e))
                return
        preds = predict_sequence(self.coeffs, self.values)
        x = list(range(1, len(self.values)+1))
        actual = self.values
        predicted = [p if p is not None else np.nan for p in preds]

        self.ax.clear()
        self.ax.plot(x, actual, marker='o', label="Дійсне")
        self.ax.plot(x, predicted, marker='s', linestyle='--', label="Спрогнозоване (one-step)")
        self.ax.set_xlabel("Індекс точки")
        self.ax.set_ylabel("Значення")
        self.ax.set_title("Порівняння результатів моделювання")
        self.ax.legend()
        self.ax.grid(True)
        self.canvas.draw()

    def export_table(self):
        if not self.values:
            messagebox.showwarning("Експорт", "Немає даних для експорту.")
            return
        if self.coeffs is None:
            try:
                self.coeffs = fit_model_coeffs(self.values)
            except Exception as e:
                messagebox.showerror("Помилка", str(e))
                return
        preds = predict_sequence(self.coeffs, self.values)
        rows = []
        for i, val in enumerate(self.values):
            pred = preds[i]
            err = None if pred is None else (pred - val)
            rows.append({"index": i+1, "actual": val, "predicted": (None if pred is None else pred), "error": (None if err is None else err)})
        # ask file path
        if PANDAS_AVAILABLE:
            path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files","*.xlsx"),("CSV","*.csv")])
            if not path:
                return
            if path.lower().endswith(".xlsx"):
                df = pd.DataFrame(rows)
                df.to_excel(path, index=False)
                messagebox.showinfo("Експорт", f"Експортовано в {path}")
            else:
                # csv
                df = pd.DataFrame(rows)
                df.to_csv(path, index=False)
                messagebox.showinfo("Експорт", f"Експортовано в {path}")
        else:
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")])
            if not path:
                return
            with open(path, "w", newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=["index","actual","predicted","error"])
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
            messagebox.showinfo("Експорт", f"Експортовано CSV в {path}")

    def on_compute_horizon(self):
        if len(self.values) < 3:
            messagebox.showerror("Горизонт", "Потрібно мінімум 3 значення.")
            return
        try:
            rel = float(self.rel_err_entry.get())
        except:
            try:
                rel = float(self.rel_err_entry.get().replace(",", "."))
            except:
                messagebox.showerror("Параметр", "Невірне значення відносної похибки.")
                return
        H = compute_horizon(self.values, rel_error_threshold=rel)
        self.horizon_label.config(text=f"Горизонт прогнозування: {H} крок(ів) при порозі {rel:.3f}")

# ---------- run ----------
if __name__ == "__main__":
    app = KGApp()
    app.mainloop()
