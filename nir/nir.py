import tkinter as tk
from tkinter import ttk
import numpy as np
import math
from math import pi

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class NonlinearWaveSolver:

    def __init__(
        self,
        j=5,
        mm=13,
        n0=0.1,
        U=3,
        kz=500,
        hz=3.6,
        z0=-9,
        ht=2.5,
        mf=0.1,
        bet=0.01,
        u=0.95,
        kk=15,
        a111=0.25,
        TT=250,
        lll=500,
        nn_max=100
    ):

        self.j = j
        self.mm = mm
        self.n0 = n0
        self.U = U
        self.kz = kz
        self.hz = hz
        self.z0 = z0
        self.ht = ht
        self.mf = mf
        self.bet = bet
        self.u = u
        self.kk = kk
        self.a111 = a111
        self.TT = TT
        self.lll = lll
        self.nn_max = nn_max

        self.gam = np.sqrt(1 - u**2)

        self.kx = kz + 1

        self.x_grid = np.linspace(-pi, pi, 801)

        self.results = None

    def ee0_of_x_i(self, x, i_idx):

        b = np.cos(
            self.mf + pi * (np.arange(1, self.mm + 1)) / self.mm
        )

        return np.sqrt(
            1.0
            + 4.0 * np.cos(x) * b[i_idx]
            + 4.0 * b[i_idx]**2
        )

    def ee_of_x_i(self, x, i_idx):

        e0 = self.ee0_of_x_i(x, i_idx)

        term = (
            e0**2
            - 2.0 * (1.0 - 2.0 * self.n0)
            * self.U * e0
            + self.U**2
        ) / 2.0

        return np.sqrt(
            e0 / 2.0
            + self.U / 2.0
            + term
        )

    def tt_of_x_i(self, x_arr, i_idx):

        ee_vals = self.ee_of_x_i(x_arr, i_idx)

        exp_term = np.clip(
            self.j - ee_vals,
            -700,
            700
        )

        return 1.0 / (
            1.0 + np.exp(exp_term)
        )

    def conn_term(self, arr, k_idx, i_idx):

        val = 0.0

        if 0 <= k_idx-1 < arr.shape[0] and 0 <= i_idx+1 < arr.shape[1]:
            val += arr[k_idx-1, i_idx+1]

        if 0 <= k_idx+1 < arr.shape[0] and 0 <= i_idx-1 < arr.shape[1]:
            val += arr[k_idx+1, i_idx-1]

        if 0 <= k_idx < arr.shape[0] and 0 <= i_idx < arr.shape[1]:
            val += arr[k_idx, i_idx]

        return val


    def run(self):

        A = np.zeros((self.mm, self.kk))

        for i_idx in range(self.mm):

            ee_vals = self.ee_of_x_i(
                self.x_grid,
                i_idx
            )

            vv_vals = np.gradient(
                ee_vals,
                self.x_grid
            )

            for k_idx in range(1, self.kk + 1):

                A[i_idx, k_idx - 1] = np.trapz(
                    vv_vals * np.sin(k_idx * self.x_grid),
                    self.x_grid
                ) / (2.0 * pi)

        tt_table = np.array([
            self.tt_of_x_i(self.x_grid, i_idx)
            for i_idx in range(self.mm)
        ])

        hh = np.zeros((self.kk, self.x_grid.size))

        for k_idx in range(self.kk):

            hh[k_idx, :] = np.sum(
                A[:, k_idx][:, None] * tt_table,
                axis=0
            )

        h_k = np.trapz(
            hh * np.cos(self.x_grid),
            self.x_grid,
            axis=1
        )

        f = np.zeros(self.kk)

        f[0] = 1.0

        for k_idx in range(1, self.kk):

            f[k_idx] = h_k[k_idx] / (
                h_k[0] + 1e-16
            )

        ks_array = (
            self.z0
            + np.arange(self.kx) * self.hz
        )

        p1_1 = 4.0 * np.arctan(
            np.exp(
                np.clip(
                    ks_array / self.gam,
                    -700,
                    700
                )
            )
        )

        p1_2 = 4.0 * np.arctan(
            np.exp(
                np.clip(
                    (
                        ks_array
                        - 1.1019 * self.u * self.ht
                    ) / self.gam,
                    -700,
                    700
                )
            )
        )

        qq1 = np.zeros((self.lll, self.kx))
        qq2 = np.zeros((self.lll, self.kx))

        for k_idx in range(self.lll):

            qq1[k_idx, :] = (
                p1_1
                * np.exp(-self.bet * (k_idx)**2)
            )

            qq2[k_idx, :] = (
                p1_2
                * np.exp(-self.bet * (k_idx)**2)
            )

        aa1 = (self.ht / self.hz)**2
        aa2 = self.ht**2

        rr = (
            1.0
            + self.a111
            * np.cos(
                2.0 * np.pi
                * np.arange(self.kx)
                / self.TT
            )
        )

        qq_main = np.zeros((self.lll, self.kx))
        qq_main_prev = np.zeros_like(qq_main)

        alpha = 0.1
        clip_val = 10.0


        for nn in range(1, self.nn_max + 1):

            qq_main_prev[:, :] = qq_main[:, :]

            for k_idx in range(self.lll):

                qq_main[k_idx, 0] = (
                    4 * qq2[k_idx, 1]
                    - qq2[k_idx, 2]
                ) / 3

                qq_main[k_idx, -1] = (
                    4 * qq2[k_idx, -2]
                    - qq2[k_idx, -3]
                ) / 3

            for k_idx in range(self.lll):

                for i_idx in range(1, self.kx - 1):

                    q2 = qq2[k_idx, i_idx]

                    laplace_like = (
                        qq2[k_idx, i_idx + 1]
                        - 2 * q2
                        + qq2[k_idx, i_idx - 1]
                    )

                    sum_f_sin = 0.0

                    for s in range(2, self.kk + 1):

                        sum_f_sin += (
                            f[s - 1]
                            * math.sin(s * q2)
                        )

                    conn_val = self.conn_term(
                        qq2,
                        k_idx,
                        i_idx
                    )

                    new_q = (
                        -2 * q2
                        - qq_main_prev[k_idx, i_idx]
                        + aa1 * laplace_like * rr[i_idx]
                        + aa2 * (
                            math.sin(q2)
                            + sum_f_sin
                        )
                        + conn_val
                    )

                    qq_main[k_idx, i_idx] = (
                        (1 - alpha)
                        * qq_main_prev[k_idx, i_idx]
                        + alpha * new_q
                    )

                    qq_main[k_idx, i_idx] = np.clip(
                        qq_main[k_idx, i_idx],
                        -clip_val,
                        clip_val
                    )

            qq2[:, :] = qq_main[:, :]

            print(
                f"nn={nn}, "
                f"max={np.max(np.abs(qq_main)):.4f}"
            )

        eee = -(
            qq_main[:, 1:]
            - qq_main[:, :-1]
        ) / (self.ht + 1e-16)

        self.results = eee

        return eee

class WaveGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Nonlinear Wave Model"
        )

        self.root.geometry("1500x900")

        self.params = {}

        main = ttk.Frame(root)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.Y)

        right = ttk.Frame(main)
        right.pack(
            side=tk.RIGHT,
            fill=tk.BOTH,
            expand=True
        )

        ttk.Label(
            left,
            text="Параметры"
        ).pack()

        defaults = {
            "j": 5,
            "mm": 13,
            "n0": 0.1,
            "U": 3,
            "kz": 500,
            "hz": 3.6,
            "z0": -9,
            "ht": 2.5,
            "mf": 0.1,
            "bet": 0.01,
            "u": 0.95,
            "kk": 15,
            "a111": 0.25,
            "TT": 250,
            "lll": 500,
            "nn_max": 100
        }

        for key, value in defaults.items():
            self.add(left, key, value)

        ttk.Button(
            left,
            text="Запуск",
            command=self.run
        ).pack(fill=tk.X)

      

        self.fig = Figure(figsize=(10, 7))

        self.canvas = FigureCanvasTkAgg(
            self.fig,
            master=right
        )

        self.canvas.get_tk_widget().pack(
            fill=tk.BOTH,
            expand=True
        )

        self.results = None
        self.history = None

    def add(self, parent, name, val):

        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X)

        var = tk.DoubleVar(value=val)

        ttk.Label(
            frame,
            text=name
        ).pack(side=tk.LEFT)

        ttk.Entry(
            frame,
            textvariable=var
        ).pack(side=tk.RIGHT)

        self.params[name] = var

    def run(self):

        solver = NonlinearWaveSolver(

            j=self.params["j"].get(),
            mm=int(self.params["mm"].get()),
            n0=self.params["n0"].get(),
            U=self.params["U"].get(),
            kz=int(self.params["kz"].get()),
            hz=self.params["hz"].get(),
            z0=self.params["z0"].get(),
            ht=self.params["ht"].get(),
            mf=self.params["mf"].get(),
            bet=self.params["bet"].get(),
            u=self.params["u"].get(),
            kk=int(self.params["kk"].get()),
            a111=self.params["a111"].get(),
            TT=int(self.params["TT"].get()),
            lll=int(self.params["lll"].get()),
            nn_max=int(self.params["nn_max"].get())
        )

        self.results = solver.run()

        self.plot()

    def plot(self):

        if self.results is None:
            return

        self.fig.clear()

        ax = self.fig.add_subplot(111)

        Z = np.nan_to_num(self.results)

        p01, p99 = np.percentile(
            Z,
            [1, 99]
        )

        Z = np.clip(Z, p01, p99)

        im = ax.imshow(
            Z,
            origin='lower',
            aspect='auto',
            cmap='jet'
        )

        ax.set_title("EEE Heatmap")

        self.fig.colorbar(im, ax=ax)

        self.canvas.draw()

if __name__ == "__main__":

    root = tk.Tk()

    app = WaveGUI(root)

    root.mainloop()