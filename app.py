"""
NE111 Term Project - Plot Digitizer (Streamlit, single file)

Flow:  1 Upload  ->  2 Calibrate (P1, P2, P3)  ->  3 Add points  ->  4 Download

* Sidebar tiers: one for the calibration points, one per dataset.
* P1/P2/P3 are labelled on the image with their typed values; data points are numbered
  to match the rows of the data table.
* Magnifier lens with crosshair (mouse, touch, keyboard) combined with whole-image zoom.
* Quick interactive tutorial (exit at any time) and a collapsible Help section at the bottom.
* Linear/log axes, rotated scans (3-point affine calibration), several datasets,
  live editable table, CSV download.

Example chart: "Line chart graph 2.png" from Wikimedia Commons
(https://commons.wikimedia.org/wiki/File:Line_chart_graph_2.png).
Add its author and licence text to EXAMPLE_AUTHOR_LICENCE below.

Accessibility (WCAG 2.2 AA where within the app's control)
* Colour is never the only cue: marker shapes, text legend, text labels.
* Helper text is full-contrast body text (st.caption is too faint for AA).
* Every control has a visible label; messages say how to fix problems.
* Keyboard operation of the image (Tab, arrows, Enter) plus typed-number alternatives.
* Links say where they go and that they open in a new tab.

The image area is a small custom Streamlit component whose HTML/JS is embedded below
(LENS_HTML) and written to a temp folder at start-up, so no extra files are needed.
"""

import base64
import colorsys
import csv
import html
import io
import pathlib
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps

st.set_page_config(page_title="Plot Digitizer", layout="wide")

# Colour-blind-friendly palette, each >= 3:1 contrast on white.
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # pink
    "#9A6700",  # dark orange
    "#6A3D9A",  # purple
    "#A50026",  # dark red
    "#006D77",  # teal
]
SHAPES = ["circle", "square", "triangle", "diamond", "inverted triangle", "hexagon"]
SYMBOLS = ["●", "■", "▲", "◆", "▼", "⬢"]

DISPLAY_W = 900       # on-screen width of the image area (CSS px, shrinks on small screens)
MAX_NATIVE_W = 1800   # largest width of the image crop sent to the browser
LENS_SIZE = 170       # magnifier diameter (CSS px)

CAL_ROLE = ["Origin", "X-axis point", "Y-axis point"]
CAL_NAME = ["P1", "P2", "P3"]

ss = st.session_state

# ----------------------------------------------------------------------------
# Built-in example: "Line chart graph 2.png" (Wikimedia Commons), 250 x 266 px.
# x-axis: weeks 1-7 (axes cross at 0, 0); y-axis: savings 25-175, gridline every 25.
# ----------------------------------------------------------------------------
EXAMPLE_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAPoAAAEKCAIAAAC0a9/HAAAAIGNIUk0AAHomAACAhAAA+gAAAIDoAAB1MAAA6mAAADqYAAAX"
    "cJy6UTwAAAAGYktHRAD/AP8A/6C9p5MAAAAJcEhZcwAADsMAAA7DAcdvqGQAAAAHdElNRQfqCB0GLQtafakSAAA+6klEQVR4"
    "2u1deVxUVft/7sYM28AM+yKC4oKioogLYK7hlgvinrm8lXtab4bbm1qalS2vvfWr3vKXVmqZaW6oZeZCQv5cEXFBUhERUJaB"
    "YYaZudvvj6O3CRBx7kVhPN8/+AwD88w5537vc59zzvN8DyGKImBgPBkg8RBgYLpjYGC6Y2BgumNgYLpjYGC6Y2A8JtCNuXH3"
    "WyQlCEK+2TqM2H7vA7/rgdbqsF/PTz1Ue+QM7AO/5WFbjr17fa8HGllBEHieF0WRIAhRFNFr23942GssiqIgCIIgSL/afqPt"
    "V/A8Xwc5pI/bNqn+DUA/6/6U7f8TBIGabV/fa222ZE16jQa81l7b0d9GCKLRNhpR/H6/yrdZzStLd1SD+q36279fe+S3sD4W"
    "GnocHheoFStWNE7XTpLk1atXv/vuu/T09OLi4sDAwJ9//nn79u2CIDRv3lzyjsghSf4YXSTbPyHSSP8DAJ999tnp06e7du0q"
    "vU8QhMStc+fO/fzzz3/++eehQ4fUarWvry/yZxL/JKcoCEJFRcWKFSv8/f29vb05jkM+GN1F6CM1XTjHcd9///0vv/xitVqb"
    "N28uPbukZqMmkSSJPmUymbZt25adnf3HH39cuXKlbdu26FtqbY/tO5JB5JLRVyDLv/32286dO7OysoKDg9PT09Hr0NDQmzdv"
    "fvvttyEhIW5ubujhJhlExs+fP79582Y3Nzc0LFKzJd/R2O8TsfEBDS7HcRUVFf379weAgwcPiqI4Z86cVatW5efnsyxr+88P"
    "ZZnjuM6dO1MUVVxcbPsn9EC/fv16VFTUjRs3iouLExIS/ud//sfWfs3vunXrlr+///bt22vtQrU3UbNTUlJcXFzef//9nj17"
    "VougajZVFMUXX3xxxYoVLMuuX78+Li6O4zjJcs2vqGmnmk30D2fPngWA9u3bWyyWzMxMAOjUqZPVas3JyXnxxRcrKiru15Fz"
    "584BwJo1a+wb/8eOxjhVlVyju7t7eHj44cOHu3XrtnPnzmHDhg0cOBD9T0FBwYkTJ2JiYgICAtLS0tzc3CiKys7OHjJkyJ07"
    "d65fv+7h4REUFHT+/PmoqChBENLS0lxdXZ966imKonbv3v3222+r1eqysrLjx4+7urpGRkZ6eHgQBHHhwoXMzMxjx46NHz9+"
    "y5Yt2dnZBEFcvXr1/PnzzZo169y5c0ZGRmVlZUBAAMMwt27d8vT03LBhQ7du3XJycoqKioKDg0+ePNmuXbuIiAgAuHLlSk5O"
    "TnBwsJOTU/PmzZ2cnHie37dvn9ls7ty588yZM00m07Fjx3Q6XXR0tF6vz8jICAsLKyoqEgShW7duyMH//vvvLVq0KCsrmzp1"
    "alhYmNVqdXZ2PnLkCEmSvXr1Onv2rNFoDAwMpCgqLy8vLi4OtbZ3795qtfr48eN+fn4Gg6GoqGjgwIE0TaNnYKdOnUaPHv3z"
    "zz9XVlZGRka2aNHi5s2bgiAUFxePGzfO3d09Ozv78uXLsbGxXl5eAPD7779brdZ+/fr5+voyDKNSqW7fvn3y5MmOHTui50NF"
    "RUVYWFirVq3Q0wNPVe188pjNZoqiXnrppQ8//HDgwIEsywqCcPbs2TFjxnh4eIwaNaqgoODLL7/s0aNHenr6/PnzX3jhBUEQ"
    "evfu/dZbbzk7O+/cuRPFLc2aNUtOTp49e7YoihkZGS+//DJBEM8884y7u/uJEyf++OMPkiQFQejcubO/v/+ECRMGDBiQkZHR"
    "rVu3TZs2jR49unXr1v369duyZcuVK1fi4+OPHz+u1+v37t1bWlo6ZMiQo0eP5ufnx8fHf/TRR9u2bYuLiysrK0tJSRkwYICb"
    "m9uQIUPeeOMNq9WKnKvZbEYe0Wq1PvXUUxaLZe3atUuWLFGpVC+88MKwYcOWLVv2j3/8Q5oRJiUlpaSkREZGvvfee0899ZSz"
    "s/Ozzz6bmZm5e/fud95558KFC/Hx8adPny4pKTl06NDBgwdnz57t4uIydOhQjuOWLFnSq1evM2fOjBs37vXXX0dcRy554sSJ"
    "BoPhyJEj58+fHzhwIPp4bm5uhw4dDhw4MH/+fLVaPXz4cKPROGfOnNTU1NTU1OTkZBcXF5Zlvb29L1++/O2336pUqmXLlm3d"
    "utXT0/Orr76S/BQOZh46nkHMnjp1KkEQgwcPBoCXX34ZPa9feOEFrVZ76tQpX1/f7du3v/fee6gjkyZN8vf3Ry8CAwMzMzMP"
    "HjxYVFQ0d+7cnJyc3r17t23bVhAEq9UqiuLt27cZhhk8eHBGRobBYJCCh8uXL48ePRoNTmpq6rFjxxYvXpydne3p6Tlt2jRR"
    "FH18fKZNm3bkyJE///yzvLwcALZu3Zqfnw8Ae/bsuXTpEgCcO3duzpw5Wq1WFMWAgIAXXnhBFMWqqipRFN9//33U2nfeeQe9"
    "+OSTT1CMPmDAgMjIyMrKyosXLwr3gD6i1WoBYMqUKdeuXQOATz/9dOnSpZ06dRIEwdfXd/r06YcOHSoqKho8eHDHjh2PHz/u"
    "4uJy5syZKVOmBAYGiqLYpUuXXr16ofsNhW3l5eUeHh6DBg3auHHjrVu3vLy8+vXr980334ii2L9//5iYmMOHD/v6+n7zzTee"
    "np6rV69evXp127Ztc3Nz3dzcxo0bN3XqVBSbjR07VqvV/vDDD4WFhchyYw5mGrV3JwiCpmmSJL/55pvJkyevXbt2w4YNJEne"
    "vn0bADQazYkTJwYNGlRWVqZSqZBTcXd3B4BXXnnl1q1bb775Zrt27Tw8PBiG2bt3r7Ozs5ubG0EQDMNwHOfl5bVnz57MzMyY"
    "mJgLFy4AAEVRR48e9fHx2bp164EDBzQazbp16yIjI/Py8tLT0z09PWmaFkXxlVde2bhxY2pqamhoqF6vp2mapmmO42iaJgjC"
    "ZDIxDGOxWBYsWBAaGvr999+3bNkyMTFREAQUnPA8T1EUisecnZ0BwNXVFQAMBgNFUb6+vq6urm3btkXdv337dmpq6quvvpqV"
    "lfXss89u3LgxKysLAMxm8/Tp03fv3k0QxLx589avX3/8+HEfH5+8vDxRFH19fS9cuBAREVFZWenm5iYIAsMwrq6uaBKJZroa"
    "jWbMmDH79+/neT4gICAxMfG3334LCgoSRbGkpMRsNoeEhGRkZLRq1Uqv11sslokTJx45cgSZKioq2rBhw7p16wBg7dq1/fv3"
    "Hzt27Pvvvy/NoXEwYw84jrt9+zbP87dv3/7ss89atGgxbdq0w4cPjxo1qqys7NKlS0VFRQUFBeXl5RaLheO44uLioqIii8US"
    "FRXVsWPH8vJyf3//devW/fvf/+7UqZPFYsnLy0OxBE3TGRkZpaWlly5datas2YkTJ9CD+OTJk6+++irP8wMGDIiIiIiLi1u8"
    "ePHGjRu7dOlSXFxcWFgoiuJzzz0HAG3atCFJ0mAwcBxXXl5uMpnQ3NpoNLIsazabc3JydDqdKIrr1q0bMmQISZIoqC0pKeF5"
    "vrKycsSIEVVVVUVFRVlZWa1atfLy8srNzb116xbHceg5g+LgxYsXX7p0KSAgYMSIEe3atevevbtOp9u/f39VVVVWVpbVap08"
    "ebIoim3atAGAp59+OjMz886dOzdu3CgpKSkrKysoKOB5vrCwsLCw0HZNXRTF4cOHu7u7Dxo0SBTFxMREHx+fLl26EASBjBQX"
    "F+fk5Gi12hYtWuzfv99kMmVlZRmNxrKysnHjxq1cuXLWrFnHjh3btWvXd999t2zZsl9++QUtcOGFSDsXIrOysrKzs1u3bs0w"
    "TFhYmCiKfn5+BQUFs2bNcnNz27ZtmyiK8fHx586dCwoKatGihV6vDwoK6tmzp4eHBwDExcW1a9eOoqibN29yHNexY0ee5/v3"
    "74+eAEajMSUlxWAwhIaGTps2TaVSkSRZWVl56tSpysrKs2fPtm3bdvr06SzLlpeXu7q6hoeH0zQ9aNAgrVbr5eU1bNgwtVp9"
    "9uxZQRBatGhhtVoBoGXLljzPkyQZERFhMBjefffdI0eOfPnllydPnhw+fDjy+qdOnQoICHB3dx84cGDz5s3/7//+TxTF9957"
    "j2XZK1euhISEREZGogkiehpcvHjxypUrRUVFOTk5S5YsCQsLi4+PP3To0JkzZ+Lj45s3b67RaLy9vUeMGKFSqXr37m0ymXbs"
    "2OHl5RUZGXnhwoVWrVq1aNGivLy8WbNmPXv2dHFxQZYBQKfTBQcH9+7dW3odGxsrimKvXr1MJtNPP/2k0Wj69+/fr1+/33//"
    "/fjx471792ZZ1mQyhYSE9O/fv6KiguM4i8WSk5MjiuI//vEPtEDcmKeqhONVM33//fcXL17s2LFjnz59dDpdTX9juzbMsizD"
    "MNXeNBqNUoxh9xbMv/71L47jpkyZkpGR8dZbbx08eNDHx6fmxhYKcu5nRIp8ysrKUPhec/dN5pa+rQW7rUmhWiP37o06iUAU"
    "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"
    "Bw4c0Gg0JpOpW7duFotFzoVEik5Iw0wmKioqlJJxraioYFlWKVkl9ORUpFVyTLEsp9G4ph7Zz7I8AFiL99y61ddikaWFVF5e"
    "jhTF5PeusrKyVumbB1wDkiQ/+OCDO3fuODk5nT59eu7cuTExMcgH11qYRxAEikwAgGGYY8eOde7cOTg4uKSkRKfTEQTRs2dP"
    "Z2dnaUY7evRomqaDg4O7du0q32mVlZWhx4v88bp582ZgYKAidL9165a3t7eTk5NMOzzPFxQUKKKFhK5Us2bN5FgwWyCfWtSn"
    "/w1nhn/1tRWBgf4ym5Sfn+/r6ytffwoACgoKHkJWCa2ckCSZmpqKxMc6derk7e0dFRUFNjXX1T5CkiTLslevXkV/TUtLe+ut"
    "t8LDw6uqqmbPnr1mzZqYmBiGYQYNGiTpzAiCYLFYzGYzWvmRKaskTX8bWzDzwHWtenp3aeNCfsPsXhz7q1bjNXFkv+bPr9lm"
    "MFg8PT3kSHxKqr/yB0oy9dCySqIoqlSqjh07arVas9lcWFj4yy+/SHKVNc0hsr755pvo186dO2/evNlqtTo5OXl6enp5efE8"
    "HxYWZjs1kWQ5EPvlayE5tqyS/AmrrZz0QzXJVgvJwkJSsji0FzF9pFBaWsWyVkFwV0oLScExryVaqXs9ITo6esuWLcHBwQcO"
    "HPj8889jY2PvZw61kiRJd3d3d3d3AHB2dvb09PT19fX09BRFMSQkJCwsTHJOeN29CaFaDV7iq/BML2LOGODvyQghT9f4tw7J"
    "OpaERFH08vL69NNPtVrt0qVLjx49GhgYeL/VIonEtpuvNX+t6a4wmhDXqyyQuACG94ZZo4HlgGxq15CuNUYkSXLmzJnp6eka"
    "jQZpk6tUqtzc3FWrVj377LP3W4isdn9jQjsY101mGJ0Mw3vDzKS/8hybNt2lMGPkyJHz5s3z8PCQMgIKCgrc3NzutxCJ8URw"
    "/SmYmfSotZAakO7S8khMTAxSqkdvMgyDDkXAJHgSYxgzjE6GYU/BzNGPRx+mAYMZtNQ/f/78M2fOeHt7W61WQRCcnJzy8vLe"
    "fvvtyMjI+yURYDgk180WSEqGYU/djdebLtdrD2ZQzL1w4cLw8HC1Wi2F4AaDQa/XK3WEC0ZTWYcZ9VotXHcQ7y4FMx06dEDv"
    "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"
    "nKmUgJH8VtWMdeWbqq+sEtjUqsbFxRUWFvr4+BAEQdO0s7Mzqjqtw7tLgbunpyfHcXv27AkMDBRFcebMmXv37k1ISNi5c2er"
    "Vq1YlqUoasWKFXv27FGr1ZMmTXr22WetVqsc3hsMBqViJKPRWFpaandjRFEkCLKiQj9tyoTbd8rULvvXrzmtL9cKgkDaezl5"
    "njcajaigTH6sZTKZFDFlNBrRpZS/FWM0GsvKyuzWn7L1wkgh5sF0r1arWlhY+M9//hPVql69enX16tUtW7aszzHC0vPh4sWL"
    "48aNIwgiPDx83rx5FEX9+uuvSNFAFMX4+Pg7d+7odLp27dqxLHs/eZB6dpLjOCRjppQIhN17C4Ig0jRJkoTBogMo8/d1N1YB"
    "xbByhC5QyCezd1IfkSn5xELhqIJjLv9OruN49wfUqvbq1evy5cvodVVVVXFxMdSjVhU5eIqi8vPzKyoqQkNDTSbTn3/+2bJl"
    "S5Iko6Ki0F8FQRgwYADLsiEhIUijTyacnJxEUVREVslqtfr7+8s08uwyeH7BvlDV5j4DRrZoESr/QvI8j3a4FemgIqYqKyuV"
    "klViWdbPz0+R4iFJZLde3p0giD179vTo0aOiomLTpk3I0+fn5w8aNAhF3vWcMRQXF/ft25ckSbPZ/O2337Zr1y46Orpbt26S"
    "J+B5vry8vLS0FE0JZMoqoXtaQYkfO2SVpDzH0cngoxU+XtKqvPwVDw+NHL8usUG+gJHEBqW0kBxBVgkAzp8/36FDh7y8vF27"
    "dnXo0IEkydzcXJPJVM9ZM2p0p06d0P/rdLo1a9ZI209SUyRZJSQq1nRllappISUlg7+X+D+LSEEQ9PoyJyfa2dlFciX2XUIJ"
    "cnqnoClwAFkl6V8XLVoEAEFBQQcPHpT+WlVVheKQeg6rtI0qvXDIbMpqdUlJyRDgBZ8sJDhOpCiSpilJ4w7n1T1e1DVVpWn6"
    "119/zcvLGzBgQGhoKEEQzs7OD3vn2d73EvUd6ar/5dcJIAhIeg0CvOGThbi2uinQ3TbMIAiibdu2Tk5Oly5dysrKCgoKioyM"
    "pGm6Pnyt+XRzSE2lalwf9RoEesMnC+/mCGA0NpB1B9+hoaH9+vUjCOLdd9+dNWsWSv3FuZA1YxiA6lzHYUuTobsoimiVY/Pm"
    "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"
    "RXR1htEDRJwbg+FowYztoZYB/p6ZV+Cr3cSWt0RBIHAYg+FodEdLQARB5OXd/PzT97YdDXzv7Vf8vGiOB5oisGvHcDTvLggC"
    "TdPJya99//33AEBXthHEkQRwokhjrmM45lRVOoGMIJ1JuZseGNi7N9ZghqIoURTfeeedgICAwMDAQYMG2p5Pj4HhgFNVjUaz"
    "dOlSlH6DfTuGYwYzUgaIKIrFxcV6vV66DfDVxXDA2F3KT6JpWqoDxN4dw5GnqhgYmO4YGJjuGE0f0pxNqtN74ISNxqOG0XTn"
    "bFJZD8dxUI8kc7qx3anyP66sEgsopzOjiClFeqdIkxRslZyBMhgMd+7cadGiBfqVZdk6tlzoxnCPInUROfUfaB0GVfUqosTC"
    "MIz8GmGpVaiD8pukiF4N3FvFUmTxChVBKyIOY99AOTk5ffnll9nZ2TNnzuzduzcqgb8flx4/3S0WS1FRUUlJiZxSaDTipaWl"
    "6P6WX4JZVFREkqQiwhtFRUU8zyOVBDngOK6oqMjJyUkR4Y2ioiKZTULNKC8vt1qtqKRa5pgXFhYKgvBQkg1o+3zWrFnDhw9P"
    "SEho3759UlLSkCFDdDodkjmqfl89xu0YpFt09uzZvXv3uri41CoM8lCwLYeVzy1bKb/GYEoURSTXo8jgcxyniClJ1Vl+79BA"
    "Pezl43leo9H88ccfGzZsQO/ExsYuWbJk8ODBNXdgCLz7iNHUkZOT07t3b4IgEhMTJ0yY0LVrV/SIqPnAeZx0txUsUCQeRY6B"
    "53mZrZLcHsdxMhsmuT2ZrbJtmIIdlGlKEAQ0w7FdDbQDJElaLBaj0UhRlFqtruesCc2P9Xr9+++/36JFi4kTJyJNUtSwWnVT"
    "HMG7oy5YrdajR4+2a9cuKCjI7mmApF2ckpIyYsSIbt262WdKWl5IS0s7duxYUlJSeHi4dA3scwokSV65ckWv18fExMjsYEpK"
    "yunTp3v06PH000/b0Spb6aLi4uITJ060bt0arY3Y0TsAMJlMixYtqqqq0uv1o0aNmjhxIs/zJEnWbQ01wGq1SuE+ck+2I1PN"
    "goNsMyHvsmbNmgsXLti9uIb805UrVy5evBgZGTl//vwbN25IUvR2XMXc3FyO4yIiIl5//XW73YqUA8fz/KpVq1JTU+1W25I6"
    "mJWVFRMTExwcbF+r0JiIonj16tXly5e3adMmNDTUVrDpYa0ZjcZ58+Z98cUXCQkJ/v7+9cxpRV+HuI4yYaXQn7iH6o8RB+A6"
    "Gn1nZ+eIiAiZy2EEQXh5eU2bNm3ChAkdOnSwWyYXfSooKKhPnz4ajeaZZ56Rs2qB1h9OnjzZqlUrFxcXmdFjRkbGgQMHzp07"
    "FxERYd8aotSk5cuXkyR548YNtNptx+IMoqyvr2+rVq1EUbx161b37t2reegHPmSkE5Dux3KHorsUOZjN5mpv2sFRnU5HkuTF"
    "ixejoqI6dOhg37wCXQaapgsKCr7++uvffvuNZVm7e0eS5JkzZ/z9/SMjI1mWtS/lE9kRRXHYsGGff/7577//vnr1aqTDbN+c"
    "xGAwXLx4cfLkySdOnFi0aJF9z5x7Ioe8IAgXLlzQaDSurq71bJKttmE9R8OhEoBt9WPtVmNEP/Py8mbPno3CR/tMIRG1gICA"
    "9evX8zx/7dq1+2ns16c927ZtW79+/aZNm/bs2XPt2jWKoh42xJJooVKpWrZs+cEHHxQVFcmcp3p7e8fExMyYMSM7O9u+6QQa"
    "W3QrHjt2LCoqqkEnk46QMyMpsmdnZxcUFNi+aQe3DAbDypUrg4KCrl27FhkZGRcXZ8eFvCeOkFdQUBAQEBAdHR0YGGjfRgzi"
    "6Kuvvmo0Gjdv3qzX6/39/e04akGiUUpKSosWLS5fvjxw4EC794Z4nvfw8OjQocP+/fs9PDyioqKQDKh903qKoliWLS0tjY6O"
    "RpFMA5UrUCtWrHAMB280GhmGCQsLa9asmd0VHmibsKCggGEYi8USFxfn5uZmd+RQXFx89OhRjUbTt29fDw8PO+xIzxZnZ2eN"
    "RhMQEBAZGRkQEAD27qah2D07O7tz585xcXFgV86F9JGuXbtevXqVpunRo0erVCq7n4Tog9LpRtBg1Tl4m6mWB0XDWbbvmWMr"
    "US3HlFKdrbUBclolfUqprjky3aUu8DwvCRPY55LRWEtTJenEY7sXy6WlD0XE1KUsCbtDNTQvrObU7SYomp7K7GC1FcwGrbrE"
    "3v1R3IqNqnBW2SY1Ld0HTHeMJwi4eA8D0x0DA9Mdo9HOEHBQWh/g0uxGQVa06oLSAKWNfbQuxPO8bf2ENCmsttJi93rUEwU8"
    "VW1EjH+8FjDdMR5RHEKS5LVr13755ZfIyMj27dvv27ePIIg+ffr4+/sfPXq0oKBg+PDhKpXKVtkYXTiSJA8ePFhcXDxmzJhq"
    "6Y2Y/Th2b5QuhyAEQdBqtatWrdq+fbtarU5NTV26dKm7u7soitnZ2dnZ2TRNkyRpG9KgsEcQhNzc3M8++wztr0k5bZjrmO6N"
    "lOuI7p6enqtXrz527JharV6yZInRaMzPz0d/mjFjBsMwmZmZJ0+eRP9fVVWVnp6OsizbtGnj7e1NEMT58+dzcnIUPEse0x2j"
    "QeIZlBcwdOjQ69evX7p06c6dOzzPb9myxWq1FhcX+/r6bt68ubi4eMuWLS+//HJlZeX//u//mkymqVOnHj16lKIoJyen4uLi"
    "devWGY1G7NfrgINkRDZ1Bw8APM+7urr+8ccf586dQ0mUmzdv1ul0oaGhAQEB//rXvzp16gQAlZWVBoPhyJEj7du3Lysr0+l0"
    "wcHBn376qcVieeutt/z9/XHg/uCpEsZjB8dxgiAcOHCAIIiPP/5YEIQOHTp0797darVeuXJlwIAB0n8uX7582bJl6LUgCKmp"
    "qX379u3Tp09aWhrKb8ODeT/gdfdGFM8AQHx8fOvWraOiogAgISEBZd6HhIQYjcbk5OThw4dfvXq1T58+U6ZM6d69O8dxLi4u"
    "LMs6OzsvX758woQJW7du7dSpk32SBziYwXikE1YAYBimffv2MTExDMO0bNmyR48evr6+NE336tVr3759eXl5zzzzTExMjL+/"
    "/549e9Rq9ciRI7Ozs81m88iRIxmGuXz5cnR0NCrOx3SvZZzxFL7xOPj7pYxXe1OOmCamO6Z742K8FIrYSl5KWmsIqJAF/RX9"
    "iaZpKZsAz1Yx3ZsS6cFGTUly+ff7FY8YpjsGRi3AISAGpjsGBqY7BkaTxv8DmvBDmsJe9fQAAAAldEVYdGRhdGU6Y3JlYXRl"
    "ADIwMjYtMDgtMjlUMDY6NDU6MTErMDA6MDDiQ9PfAAAAJXRFWHRkYXRlOm1vZGlmeQAyMDI2LTA4LTI5VDA2OjQ1OjExKzAw"
    "OjAwkx5rYwAAACh0RVh0ZGF0ZTp0aW1lc3RhbXAAMjAyNi0wOC0yOVQwNjo0NToxMSswMDowMMQLSrwAAAAASUVORK5CYII="
)
EXAMPLE_TITLE = "Line chart graph 2.png"
EXAMPLE_URL = "https://commons.wikimedia.org/wiki/File:Line_chart_graph_2.png"
# Fill in from the Commons file page, e.g. "by Jane Doe, CC BY-SA 4.0". Shown in the credit line.
EXAMPLE_AUTHOR_LICENCE = "This file is licensed under the Creative Commons Attribution-Share Alike 4.0 International license."

EX_X0, EX_XSTEP = 44.006, 24.834     # pixel column of week 0 (the y-axis) and pixels per week
EX_Y0, EX_YSTEP = 232.395, 0.9927    # pixel row of value 0 (the x-axis) and pixels per dollar


def ex_px(week, value):
    """Pixel position in the example image of a (week, savings) point."""
    return EX_X0 + EX_XSTEP * week, EX_Y0 - EX_YSTEP * value


EX_CAL = [ex_px(0, 0), ex_px(7, 0), ex_px(0, 175)]  # P1, P2, P3
EX_CAL_TXT = ["(0, 0)", "(7, 0)", "(0, 175)"]
EX_POINTS = [(1, 12.5), (2, 50), (3, 75), (4, 100), (5, 100), (6, 125), (7, 150)]
EX_SETTINGS = {"xlabel": "Week", "ylabel": "Savings ($)", "x0": 0.0, "y0": 0.0, "x1": 7.0, "y2": 175.0}


def example_credit_md():
    who = EXAMPLE_AUTHOR_LICENCE.strip() or "see the file page for the author and licence"
    return (
        f"Example chart: [\"{EXAMPLE_TITLE}\" on Wikimedia Commons (opens in a new tab)]({EXAMPLE_URL}) "
        f"– {who}. Point markers added for this app."
    )


# ----------------------------------------------------------------------------
# Custom component: image canvas + magnifier lens (HTML/JS embedded)
# ----------------------------------------------------------------------------
LENS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Graph image</title>
<style>
  html, body { margin: 0; padding: 0; background: transparent;
               font-family: "Source Sans Pro", Arial, sans-serif; color: #31333F; }
  body { padding: 6px; }
  #wrap { position: relative; width: max-content; line-height: 0; outline: 1px solid #767676; }
  canvas { display: block; }
  #main { cursor: crosshair; }
  #main:focus-visible { outline: 3px solid #005fcc; outline-offset: 3px; }
  #ov, #lens { position: absolute; left: 0; top: 0; pointer-events: none; }
  #lens { display: none; border-radius: 50%; box-shadow: 0 2px 10px rgba(0,0,0,.55); }
  #info { margin-top: 10px; font-size: 14px; line-height: 1.4; }
  #readout { min-height: 2.8em; font-weight: 600; }
  #help { font-size: 13px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden;
        clip: rect(0 0 0 0); white-space: nowrap; }
</style>
</head>
<body>
<div id="wrap">
  <canvas id="main" tabindex="0" role="application" aria-describedby="help"></canvas>
  <canvas id="ov" aria-hidden="true"></canvas>
  <canvas id="lens" aria-hidden="true"></canvas>
</div>
<div id="info">
  <div id="readout"></div>
  <div id="help">Keyboard: press Tab to focus the image, move the crosshair with the arrow keys
  (hold Shift for bigger steps) and press Enter to select a point.</div>
</div>
<div id="live" class="sr" role="status" aria-live="polite"></div>
<script>
(function () {
  "use strict";
  const main = document.getElementById("main"), ov = document.getElementById("ov"),
        lens = document.getElementById("lens"), wrap = document.getElementById("wrap"),
        info = document.getElementById("info"), readout = document.getElementById("readout"),
        live = document.getElementById("live");
  const mctx = main.getContext("2d"), octx = ov.getContext("2d"), lctx = lens.getContext("2d");

  let A = null, img = null, imgSrc = "", cssW = 0, cssH = 0, dpr = 1, k = 1;
  let cur = null, mode = "mouse", inside = false, counter = 0, lastH = 0, lastKey = "";

  /* ---------- Streamlit component protocol ---------- */
  function post(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data || {}), "*");
  }
  function setHeight(h) { post("streamlit:setFrameHeight", { height: Math.ceil(h) }); }
  function setValue(v) { post("streamlit:setComponentValue", { value: v, dataType: "json" }); }

  /* ---------- helpers ---------- */
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function fmt(v) {
    if (!isFinite(v)) return "n/a";
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(4);
    return String(Number(v.toPrecision(6)));
  }
  function toData(ox, oy) {
    const c = A.calib, dx = ox - c.P0[0], dy = oy - c.P0[1];
    const a = c.Ainv[0][0] * dx + c.Ainv[0][1] * dy;
    const b = c.Ainv[1][0] * dx + c.Ainv[1][1] * dy;
    let u = c.u0 + a * (c.u1 - c.u0), v = c.v0 + b * (c.v2 - c.v0);
    if (c.xlog) u = Math.pow(10, u);
    if (c.ylog) v = Math.pow(10, v);
    return [u, v];
  }
  function fitHeight() {
    const h = wrap.offsetHeight + info.offsetHeight + 26;
    if (h !== lastH) { lastH = h; setHeight(h); }
  }

  /* ---------- drawing primitives ---------- */
  function shapePath(ctx, kind, x, y, r) {
    ctx.beginPath();
    if (kind === "square") { ctx.rect(x - r, y - r, 2 * r, 2 * r); }
    else if (kind === "triangle") {
      ctx.moveTo(x, y - 1.2 * r); ctx.lineTo(x + 1.1 * r, y + 0.9 * r); ctx.lineTo(x - 1.1 * r, y + 0.9 * r); ctx.closePath();
    } else if (kind === "inverted triangle") {
      ctx.moveTo(x, y + 1.2 * r); ctx.lineTo(x + 1.1 * r, y - 0.9 * r); ctx.lineTo(x - 1.1 * r, y - 0.9 * r); ctx.closePath();
    } else if (kind === "diamond") {
      ctx.moveTo(x, y - 1.3 * r); ctx.lineTo(x + 1.3 * r, y); ctx.lineTo(x, y + 1.3 * r); ctx.lineTo(x - 1.3 * r, y); ctx.closePath();
    } else if (kind === "hexagon") {
      for (let i = 0; i < 6; i++) {
        const ang = Math.PI / 3 * i;
        const px = x + r * Math.cos(ang), py = y + r * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
    } else { ctx.arc(x, y, r, 0, 2 * Math.PI); }
  }
  function drawMarker(ctx, kind, x, y, r, color) {
    [[r + 3, "#ffffff"], [r + 1.5, "#000000"], [r, color]].forEach(function (s) {
      shapePath(ctx, kind, x, y, s[0]); ctx.fillStyle = s[1]; ctx.fill();
    });
  }
  function drawLabel(ctx, text, x, y, maxW, maxH, border, up) {
    ctx.font = "bold 12px Arial, sans-serif";
    const w = Math.ceil(ctx.measureText(text).width) + 8, h = 17;
    let bx = x + 9, by = up ? y - 9 - h : y + 9;
    if (bx + w > maxW) bx = x - 9 - w;
    if (by + h > maxH) by = y - 9 - h;
    if (by < 0) by = y + 9;
    if (bx < 0) bx = 0;
    ctx.fillStyle = "#ffffff"; ctx.fillRect(bx, by, w, h);
    ctx.lineWidth = 2; ctx.strokeStyle = border || "#000000"; ctx.strokeRect(bx, by, w, h);
    ctx.fillStyle = "#000000"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    ctx.fillText(text, bx + 4, by + h / 2 + 0.5);
  }
  function drawCal(ctx, x, y, label, maxW, maxH) {
    [[5, "#ffffff"], [2, "#000000"]].forEach(function (s) {
      ctx.lineWidth = s[0]; ctx.strokeStyle = s[1]; ctx.beginPath();
      ctx.moveTo(x - 12, y); ctx.lineTo(x + 12, y); ctx.moveTo(x, y - 12); ctx.lineTo(x, y + 12); ctx.stroke();
    });
    drawLabel(ctx, label, x, y, maxW, maxH, "#000000", false);
  }
  function drawGuide(ctx, x, y, label, maxW, maxH) {
    ctx.setLineDash([]);
    ctx.lineWidth = 5; ctx.strokeStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(x, y, 11, 0, 2 * Math.PI); ctx.stroke();
    ctx.lineWidth = 2; ctx.strokeStyle = "#005fcc"; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.arc(x, y, 11, 0, 2 * Math.PI); ctx.stroke();
    ctx.setLineDash([]);
    drawLabel(ctx, label, x, y, maxW, maxH, "#005fcc", true);
  }
  function drawMarkers(ctx, tf, maxW, maxH) {
    (A.guides || []).forEach(function (g) {
      const p = tf(g.x, g.y);
      if (p[0] < -30 || p[1] < -30 || p[0] > maxW + 30 || p[1] > maxH + 30) return;
      drawGuide(ctx, p[0], p[1], g.label, maxW, maxH);
    });
    (A.markers || []).forEach(function (m) {
      const p = tf(m.x, m.y);
      if (p[0] < -30 || p[1] < -30 || p[0] > maxW + 30 || p[1] > maxH + 30) return;
      drawMarker(ctx, m.shape, p[0], p[1], 6, m.color);
      if (A.show_numbers) drawLabel(ctx, String(m.n), p[0], p[1], maxW, maxH, m.color, true);
    });
    (A.cal || []).forEach(function (c) {
      const p = tf(c.x, c.y);
      if (p[0] < -30 || p[1] < -30 || p[0] > maxW + 30 || p[1] > maxH + 30) return;
      drawCal(ctx, p[0], p[1], c.label, maxW, maxH);
    });
  }

  /* ---------- layers ---------- */
  function layout() {
    if (!img || !A || !img.naturalWidth) return false;
    const avail = Math.max(160, document.documentElement.clientWidth - 14);
    let w = Math.min(avail, A.display_w || img.naturalWidth);
    let h = w * img.naturalHeight / img.naturalWidth;
    if (h > 1100) { w = w * 1100 / h; h = 1100; }
    w = Math.round(w); h = Math.round(h);
    dpr = window.devicePixelRatio || 1;
    const key = [w, h, dpr, A.lens_size].join("/");
    if (key !== lastKey) {
      lastKey = key; cssW = w; cssH = h; cur = null;
      [main, ov].forEach(function (c) {
        c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
        c.style.width = w + "px"; c.style.height = h + "px";
      });
      lens.width = Math.round(A.lens_size * dpr); lens.height = Math.round(A.lens_size * dpr);
      lens.style.width = A.lens_size + "px"; lens.style.height = A.lens_size + "px";
    }
    k = cssW / img.naturalWidth;
    return true;
  }
  function drawMain() {
    if (!img || !A) return;
    mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    mctx.clearRect(0, 0, cssW, cssH);
    mctx.imageSmoothingEnabled = true; mctx.imageSmoothingQuality = "high";
    mctx.drawImage(img, 0, 0, cssW, cssH);
    drawMarkers(mctx, function (x, y) { return [x * k, y * k]; }, cssW, cssH);
    main.setAttribute("aria-label", A.aria || "Graph image");
    main.style.cursor = A.lens_on ? "none" : "crosshair";
    main.style.touchAction = A.lens_on ? "none" : "auto";
  }
  function isVisible() { return cur && (mode !== "mouse" || inside); }
  function drawOverlay() {
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, cssW, cssH);
    if (!isVisible() || !(A.lens_on || mode === "key")) return;
    const g = 5, len = 14;
    [[5, "#ffffff"], [2, "#000000"]].forEach(function (s) {
      octx.lineWidth = s[0]; octx.strokeStyle = s[1]; octx.beginPath();
      octx.moveTo(cur.x - g - len, cur.y); octx.lineTo(cur.x - g, cur.y);
      octx.moveTo(cur.x + g, cur.y); octx.lineTo(cur.x + g + len, cur.y);
      octx.moveTo(cur.x, cur.y - g - len); octx.lineTo(cur.x, cur.y - g);
      octx.moveTo(cur.x, cur.y + g); octx.lineTo(cur.x, cur.y + g + len);
      octx.stroke();
    });
  }
  function drawLens() {
    if (!A.lens_on || !isVisible()) { lens.style.display = "none"; return; }
    const L = A.lens_size, M = A.mag, c = L / 2;
    lens.style.display = "block";
    lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    lctx.clearRect(0, 0, L, L);
    lctx.save();
    lctx.beginPath(); lctx.arc(c, c, c, 0, 2 * Math.PI); lctx.clip();
    lctx.fillStyle = "#ffffff"; lctx.fillRect(0, 0, L, L);
    const ox = cur.x - L / (2 * M), oy = cur.y - L / (2 * M);
    lctx.imageSmoothingEnabled = (M * k) < 3;   /* crisp pixels when strongly magnified */
    lctx.drawImage(img, ox / k, oy / k, L / (M * k), L / (M * k), 0, 0, L, L);
    drawMarkers(lctx, function (x, y) { return [(x * k - ox) * M, (y * k - oy) * M]; }, L, L);
    const gap = 6;
    [[5, "#ffffff"], [2, "#000000"]].forEach(function (s) {
      lctx.lineWidth = s[0]; lctx.strokeStyle = s[1]; lctx.beginPath();
      lctx.moveTo(0, c); lctx.lineTo(c - gap, c); lctx.moveTo(c + gap, c); lctx.lineTo(L, c);
      lctx.moveTo(c, 0); lctx.lineTo(c, c - gap); lctx.moveTo(c, c + gap); lctx.lineTo(c, L);
      lctx.stroke();
    });
    lctx.restore();
    lctx.beginPath(); lctx.arc(c, c, c - 1.5, 0, 2 * Math.PI);
    lctx.lineWidth = 3; lctx.strokeStyle = "#ffffff"; lctx.stroke();
    lctx.beginPath(); lctx.arc(c, c, c - 3, 0, 2 * Math.PI);
    lctx.lineWidth = 1.5; lctx.strokeStyle = "#000000"; lctx.stroke();
    let lx = cur.x - c, ly = cur.y - c;
    if (mode === "touch") ly -= L * 0.85;          /* keep the finger from covering the lens */
    lx = Math.max(0, Math.min(cssW - L, lx)); ly = Math.max(0, Math.min(cssH - L, ly));
    lens.style.left = lx + "px"; lens.style.top = ly + "px";
  }
  function updateReadout() {
    if (!cur) {
      readout.textContent = "Move the pointer over the image to see its position" +
        (A && A.calib ? " and values." : ".");
      return;
    }
    const col = A.left + (cur.x / k) / A.scale, row = A.top + (cur.y / k) / A.scale;
    let t = "Pointer: column " + Math.round(col) + ", row " + Math.round(row) + " (image pixels)";
    if (A.calib) { const d = toData(col, row); t += "  |  " + A.xlabel + " = " + fmt(d[0]) + ",  " + A.ylabel + " = " + fmt(d[1]); }
    readout.textContent = t;
  }
  function refresh() { updateReadout(); drawOverlay(); drawLens(); fitHeight(); }

  /* ---------- selecting a point ---------- */
  function select(c) {
    counter += 1;
    setValue({ fx: c.x / cssW, fy: c.y / cssH, t: Date.now() + "-" + counter });
  }
  function posFrom(e) {
    const r = main.getBoundingClientRect();
    return { x: clamp(e.clientX - r.left, 0, cssW), y: clamp(e.clientY - r.top, 0, cssH) };
  }

  main.addEventListener("pointermove", function (e) {
    if (!A) return;
    if (e.pointerType === "touch") { if (!A.lens_on) return; mode = "touch"; } else { mode = "mouse"; }
    cur = posFrom(e); inside = true; refresh();
  });
  main.addEventListener("pointerenter", function (e) { if (e.pointerType !== "touch") { mode = "mouse"; inside = true; } });
  main.addEventListener("pointerleave", function (e) {
    if (e.pointerType === "touch") return;
    inside = false; refresh();
  });
  main.addEventListener("pointerdown", function (e) {
    if (!A || !A.lens_on) return;
    mode = e.pointerType === "touch" ? "touch" : "mouse";
    cur = posFrom(e); inside = true;
    try { main.setPointerCapture(e.pointerId); } catch (err) {}
    refresh();
  });
  main.addEventListener("pointerup", function (e) {
    if (!A || !A.lens_on) return;
    if (e.pointerType !== "touch" && e.button !== 0) return;
    cur = posFrom(e);
    select(cur);
    if (e.pointerType === "touch") { cur = null; inside = false; }
    refresh();
  });
  main.addEventListener("click", function (e) {
    if (!A || A.lens_on) return;
    select(posFrom(e));
  });
  main.addEventListener("keydown", function (e) {
    if (!A) return;
    const step = e.shiftKey ? 10 : 1;
    let dx = 0, dy = 0;
    if (e.key === "ArrowLeft") dx = -step;
    else if (e.key === "ArrowRight") dx = step;
    else if (e.key === "ArrowUp") dy = -step;
    else if (e.key === "ArrowDown") dy = step;
    else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (!cur) cur = { x: cssW / 2, y: cssH / 2 };
      mode = "key"; select(cur); refresh();
      live.textContent = "Point selected. " + readout.textContent;
      return;
    } else { return; }
    e.preventDefault();
    mode = "key";
    if (!cur) cur = { x: cssW / 2, y: cssH / 2 };
    cur = { x: clamp(cur.x + dx, 0, cssW), y: clamp(cur.y + dy, 0, cssH) };
    refresh();
    live.textContent = readout.textContent;
  });
  main.addEventListener("focus", function () {
    if (!A || !main.matches(":focus-visible")) return;
    if (!cur) cur = { x: cssW / 2, y: cssH / 2 };
    mode = "key"; refresh();
  });
  main.addEventListener("blur", function () {
    if (mode === "key") { mode = "mouse"; inside = false; refresh(); }
  });

  /* ---------- render from Streamlit ---------- */
  function redrawAll() { if (layout()) { drawMain(); refresh(); } }
  function render(args) {
    A = args;
    if (A.image !== imgSrc) {
      imgSrc = A.image; img = new Image();
      img.onload = redrawAll; img.src = imgSrc;
    } else if (img && img.complete) { redrawAll(); }
  }
  window.addEventListener("message", function (ev) {
    const d = ev.data;
    if (!d || d.type !== "streamlit:render") return;
    if (d.theme && d.theme.textColor) document.body.style.color = d.theme.textColor;
    render(d.args || {});
  });
  let lastW = 0;
  new ResizeObserver(function () {
    const w = document.documentElement.clientWidth;
    if (w !== lastW) { lastW = w; if (img && A && img.complete) redrawAll(); }
  }).observe(document.documentElement);

  post("streamlit:componentReady", { apiVersion: 1 });
  setHeight(60);
})();
</script>
</body>
</html>
"""


@st.cache_resource
def get_lens_component():
    """Write the embedded component to a folder and declare it."""
    folders = [
        pathlib.Path(tempfile.gettempdir()) / "plot_digitizer_lens_v5",
        pathlib.Path(__file__).resolve().parent / "_lens_component",
    ]
    for folder in folders:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / "index.html"
            if not target.exists() or target.read_text(encoding="utf-8") != LENS_HTML:
                target.write_text(LENS_HTML, encoding="utf-8")
            return components.declare_component("plot_digitizer_lens", path=str(folder))
        except Exception:
            continue
    raise RuntimeError("Could not create the image component folder.")


# ----------------------------------------------------------------------------
# Small UI helper
# ----------------------------------------------------------------------------
def note(text):
    """Small helper text in full-contrast colour (st.caption is too faint for WCAG AA).
    `text` may contain <b> tags; escape any user-supplied text with html.escape first."""
    st.markdown(f"<span style='font-size:0.9rem'>{text}</span>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------
def bump():
    """Changing this counter re-creates the data table widget (clears stale edits)."""
    ss.nclicks += 1


def contrast_on_white(hex_colour):
    c = [int(hex_colour[k:k + 2], 16) / 255 for k in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 1.05 / (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] + 0.05)


def dataset_color(i):
    """A different colour for every dataset: the fixed palette first, then generated hues."""
    if i < len(PALETTE):
        return PALETTE[i]
    hue, val = (i * 0.61803398875) % 1.0, 0.72
    while True:
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, val)
        hex_colour = "#%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))
        if contrast_on_white(hex_colour) >= 3.0 or val <= 0.3:
            return hex_colour
        val -= 0.04


def new_dataset(name=None):
    i = ss.ds_counter
    ss.ds_counter += 1
    ss.datasets.append(
        {
            "id": i,
            "name": name or f"Dataset {i + 1}",
            "color": dataset_color(i),
            "shape": i % len(SHAPES),
            "points": [],  # stored in ORIGINAL image pixel coordinates
        }
    )


def init_state():
    defaults = {
        "datasets": [], "ds_counter": 0, "cal": [], "nclicks": 0,
        "file_id": None, "file_name": "", "image": None, "active_idx": 0,
        "new_ds_name": "", "lens_on": False, "last_t": None, "last_upload": None,
        "uploader_n": 0, "is_example": False, "show_guides": True,
        "xlabel_in": "x", "ylabel_in": "y", "xscale": "Linear", "yscale": "Linear",
        "zoom": 1.0, "pan_x": 50, "pan_y": 50, "tut_on": False, "tut_step": 0,
    }
    for k, v in defaults.items():
        ss.setdefault(k, v)
    if not ss.datasets:
        new_dataset()


def reset_all():
    ss.datasets = []
    ss.ds_counter = 0
    ss.cal = []
    ss.active_idx = 0
    ss.zoom, ss.pan_x, ss.pan_y = 1.0, 50, 50
    new_dataset()
    bump()


def cb_add_dataset():
    name = ss.get("new_ds_name", "").strip() or None
    new_dataset(name)
    ss.active_idx = len(ss.datasets) - 1
    ss.new_ds_name = ""
    bump()


def cb_select_dataset(i):
    ss.active_idx = i
    bump()


def cb_delete_dataset(i):
    ss.datasets.pop(i)
    if not ss.datasets:
        new_dataset()
    if i < ss.active_idx:
        ss.active_idx -= 1
    ss.active_idx = max(0, min(ss.active_idx, len(ss.datasets) - 1))
    bump()


def cb_undo(i):
    pts = ss.datasets[i]["points"]
    if pts:
        pts.pop()
    bump()


def cb_clear_points(i):
    ss.datasets[i]["points"] = []
    bump()


def cb_reset_cal():
    ss.cal = []
    bump()


def cb_undo_cal():
    if ss.cal:
        ss.cal.pop()
    bump()


def cb_toggle_lens():
    ss.lens_on = not ss.lens_on


def cb_load_example():
    """Load the built-in chart and pre-fill the axis names, scales and typed values."""
    ss.image = load_image(io.BytesIO(base64.b64decode(EXAMPLE_B64)))
    ss.file_id = "example-chart"
    ss.file_name = f"Example chart ({EXAMPLE_TITLE})"
    ss.is_example = True
    ss.show_guides = True
    ss.last_upload = None
    ss.uploader_n += 1  # empties the upload box so it cannot overwrite the example
    ss.xlabel_in, ss.ylabel_in = EX_SETTINGS["xlabel"], EX_SETTINGS["ylabel"]
    ss.xscale, ss.yscale = "Linear", "Linear"
    ss["x0_False"], ss["y0_False"] = EX_SETTINGS["x0"], EX_SETTINGS["y0"]
    ss["x1_False"], ss["y2_False"] = EX_SETTINGS["x1"], EX_SETTINGS["y2"]
    reset_all()


def cb_tut_start():
    ss.tut_on = True
    ss.tut_step = 0


def cb_tut_exit():
    ss.tut_on = False


def cb_tut_next():
    ss.tut_step = min(ss.tut_step + 1, len(TUT_STEPS) - 1)


def cb_tut_back():
    ss.tut_step = max(ss.tut_step - 1, 0)


# ----------------------------------------------------------------------------
# Image handling
# ----------------------------------------------------------------------------
def load_image(file) -> Image.Image:
    img = Image.open(file)
    try:
        img.seek(0)  # first frame of GIF / multi-page TIFF
    except Exception:
        pass
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # 16-bit / float greyscale -> 8-bit
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.array(img).astype(float)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))

    # Flatten transparency onto white
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "white")
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")  # greyscale and colour both end up as RGB


def view_data_url(img, box):
    """PNG data-URL of the cropped view (cached) and its native-px / original-px ratio."""
    key = (ss.file_id, box)
    if ss.get("view_key") == key:
        return ss.view_url, ss.view_vs
    left, top, right, bottom = box
    crop = img.crop(box)
    cw, ch = right - left, bottom - top
    vs = 1.0
    if cw > MAX_NATIVE_W:
        vs = MAX_NATIVE_W / cw
        crop = crop.resize((MAX_NATIVE_W, max(1, int(round(ch * vs)))), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    ss.view_key, ss.view_url, ss.view_vs = key, url, vs
    return url, vs


# ----------------------------------------------------------------------------
# Calibration (3-point affine => handles rotation and skew)
# ----------------------------------------------------------------------------
def fwd(v, is_log):
    return np.log10(v) if is_log else v


def inv(u, is_log):
    return 10.0 ** u if is_log else u


def validate_calibration(x0, y0, x1, y2, xlog, ylog):
    if xlog and (x0 <= 0 or x1 <= 0):
        return "Log x-axis: P1 x and P2 x must both be greater than 0 (sidebar, step 3)."
    if ylog and (y0 <= 0 or y2 <= 0):
        return "Log y-axis: P1 y and P3 y must both be greater than 0 (sidebar, step 3)."
    if x1 == x0:
        return "P2 x must be different from P1 x (sidebar, step 3)."
    if y2 == y0:
        return "P3 y must be different from P1 y (sidebar, step 3)."
    return None


class Calibration:
    """
    Pixel p = P0 + a*(P1-P0) + b*(P2-P0), where
      a = (u - u0)/(u1 - u0),  b = (v - v0)/(v2 - v0)
    and u, v are x, y (or log10 of them on log axes).
    P0, P1, P2 are the pixel positions of calibration points P1, P2, P3.
    Because the basis vectors are arbitrary, rotated scans work automatically.
    """

    def __init__(self, cal_px, x0, y0, x1, y2, xlog, ylog):
        self.P0 = np.array(cal_px[0], dtype=float)
        P1 = np.array(cal_px[1], dtype=float)
        P2 = np.array(cal_px[2], dtype=float)
        self.A = np.column_stack([P1 - self.P0, P2 - self.P0])
        self.ok = abs(np.linalg.det(self.A)) > 1e-9
        self.Ainv = np.linalg.inv(self.A) if self.ok else None
        self.xlog, self.ylog = xlog, ylog
        self.u0, self.u1 = fwd(x0, xlog), fwd(x1, xlog)
        self.v0, self.v2 = fwd(y0, ylog), fwd(y2, ylog)

    def to_data(self, px, py):
        a, b = self.Ainv @ (np.array([px, py], dtype=float) - self.P0)
        u = self.u0 + a * (self.u1 - self.u0)
        v = self.v0 + b * (self.v2 - self.v0)
        return float(inv(u, self.xlog)), float(inv(v, self.ylog))

    def to_pixel(self, x, y):
        a = (fwd(x, self.xlog) - self.u0) / (self.u1 - self.u0)
        b = (fwd(y, self.ylog) - self.v0) / (self.v2 - self.v0)
        p = self.P0 + self.A @ np.array([a, b])
        return float(p[0]), float(p[1])

    def to_json(self):
        return {
            "P0": self.P0.tolist(),
            "Ainv": self.Ainv.tolist(),
            "u0": float(self.u0), "u1": float(self.u1),
            "v0": float(self.v0), "v2": float(self.v2),
            "xlog": bool(self.xlog), "ylog": bool(self.ylog),
        }


# ----------------------------------------------------------------------------
# Quick tutorial content
# ----------------------------------------------------------------------------
TUT_STEPS = [
    {
        "title": "Welcome",
        "action": "load",
        "body": """
This short tutorial uses a sample chart: Kenya's savings over seven weeks.

- **Leave at any time** with the *Exit tutorial* button. Nothing you have done is lost.
- Follow along on this page. Settings are in the sidebar and the image is below this panel.
- Move through the steps with **Next** and **Back**.
""",
    },
    {
        "title": "Name your axes",
        "body": """
In the sidebar, under **2. Axes**:

1. Type **Week** in *X-axis name*.
2. Type **Savings ($)** in *Y-axis name*.
3. Leave both scales on **Linear**. Choose **Log** for an axis only if its tick labels grow by
   powers of ten (1, 10, 100…).

These names become the second row of your CSV file and the headings of the data table.
Change them to anything you like and the table headings update straight away.
""",
    },
    {
        "title": "Calibrate: select three reference points",
        "body": """
The app needs three known points to learn the scale. Select them on the image **in this order**:

1. **P1, Origin:** where the two axis lines cross. This point is (0, 0).
2. **P2, X-axis point:** where the week 7 gridline meets the x-axis.
3. **P3, Y-axis point:** where the 175 gridline meets the y-axis.

Turn on the **magnifier** (above the image) to land exactly on each spot. While the sample is loaded,
dashed rings with labels show where each point goes.
""",
    },
    {
        "title": "Label and change calibration values",
        "body": """
In the sidebar, under **3. Calibration**, type what each point is worth:

- **P1 Origin:** x value 0 and y value 0.
- **P2 X-axis point:** x value 7 (its y value is the same as P1's).
- **P3 Y-axis point:** y value 175 (its x value is the same as P1's).

Each point on the image is labelled with the values you typed, for example *P2 (7, 0)*.
**Retype a number at any time** and the labels and all your data update.

If a point landed in the wrong place, use *Undo last calibration point* or *Restart calibration*.
""",
    },
    {
        "title": "Add data points",
        "body": """
Select the centre of each black dot, working from week 1 to week 7.

- Each point gets a **number on the image**. The number matches its row in the data table.
- Point 1 sits between the 0 and 25 gridlines. Judge its position carefully: it is about 12.5.
- Made a slip? Open the dataset's section in the sidebar and press *Undo last point*.
""",
    },
    {
        "title": "Edit, move or delete points",
        "body": """
Below the image, the **Data** table lists every point of the active dataset.

- **Change a value:** select a cell, type a new number and press Enter. The marker moves to match.
- **Add a row** to create a point from typed values, or **delete a row** to remove that point.
- To place points without a pointer, open **More tools** under the table.
""",
    },
    {
        "title": "Name datasets and add more",
        "body": """
In the sidebar, under **4. Datasets**, each dataset has its own section:

- Open it to **rename** the dataset. The name is the first row of the CSV.
- Press **Add new dataset** to digitize another line. Each dataset gets its own colour **and** marker shape.
- **Add points to this dataset** chooses which dataset receives new points.
- **Undo last point**, **Remove all points** and **Delete dataset** only affect that dataset.
""",
    },
    {
        "title": "Zoom and magnifier",
        "body": """
Above the image:

- **Zoom** enlarges the whole picture. Sliders for moving the view appear once you zoom in.
- **Turn magnifier on** shows a round lens with a crosshair at the pointer. **Magnifier strength**
  sets how much it magnifies. The spot at the centre of the crosshair is the spot you select.
- **Show point numbers** hides or shows the numbers on the image.
- **Keyboard:** press Tab to reach the image, move the crosshair with the arrow keys
  (hold Shift for bigger steps) and press Enter to select.
""",
    },
    {
        "title": "Download your data",
        "body": """
Press **Download CSV file** under the data table.

- Row 1 holds the dataset names and row 2 holds your axis names.
- The rows after that hold the x and y values of each point.

That is everything. Press **Finish** to return to the app.
""",
    },
]


def render_tutorial():
    step, total = ss.tut_step, len(TUT_STEPS)
    s = TUT_STEPS[step]
    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        top_l.subheader(f"Tutorial, step {step + 1} of {total}: {s['title']}")
        top_r.button("Exit tutorial", on_click=cb_tut_exit, key="tut_exit")
        st.markdown(s["body"])
        if s.get("action") == "load":
            if ss.is_example:
                st.success("The sample chart is loaded.")
            else:
                st.button("Load the sample chart", on_click=cb_load_example, key="tut_load")
                note("This replaces the current image and points.")
        elif step > 0 and not ss.is_example:
            note("Tip: go back to step 1 and load the sample chart to follow along.")
        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Back", on_click=cb_tut_back, key="tut_back", disabled=step == 0)
        if step < total - 1:
            b2.button("Next", on_click=cb_tut_next, key="tut_next")
        else:
            b2.button("Finish", on_click=cb_tut_exit, key="tut_finish")


# ----------------------------------------------------------------------------
# Start-up and sidebar
# ----------------------------------------------------------------------------
def cal_input(label, key, default):
    """Number box whose value lives in session state (so the example can fill it in)."""
    ss.setdefault(key, float(default))
    return st.number_input(label, key=key, format="%g", step=1.0)


init_state()

head_l, head_r = st.columns([4, 1])
head_l.title("Plot Digitizer")
if not ss.tut_on:
    head_r.button("Start quick tutorial", on_click=cb_tut_start, key="tut_start")
note("Turn a picture of a graph into x-y data. Help and FAQ are at the bottom of the page.")

with st.sidebar:
    st.header("1. Image")
    up = st.file_uploader(
        "Upload a graph (PNG, JPG, GIF, TIFF, BMP)",
        type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp"],
        key=f"uploader_{ss.uploader_n}",
    )
    st.button("Load example chart", on_click=cb_load_example)
    if up is not None:
        fid = f"{up.name}-{up.size}"
        if fid != ss.last_upload:
            try:
                ss.image = load_image(up)
                ss.file_id = fid
                ss.file_name = up.name
                ss.last_upload = fid
                ss.is_example = False
                reset_all()
            except Exception as e:
                st.error(f"Could not open that image ({e}). Try saving it as PNG or JPG.")
                ss.image = None

    st.header("2. Axes")
    xlabel = st.text_input("X-axis name", key="xlabel_in")
    ylabel = st.text_input("Y-axis name", key="ylabel_in")
    xscale = st.radio("X-axis scale", ["Linear", "Log"], horizontal=True, key="xscale")
    yscale = st.radio("Y-axis scale", ["Linear", "Log"], horizontal=True, key="yscale")
    xlog, ylog = xscale == "Log", yscale == "Log"

    st.header("3. Calibration")
    with st.expander(f"Points P1, P2, P3 ({len(ss.cal)} of 3 selected)", expanded=True):
        note("Select P1, P2, P3 on the image in order, then type what each is worth.")
        st.markdown("**P1 Origin**")
        note("Any point with known x and y. It need not be (0, 0).")
        x0 = cal_input("P1 Origin – x value", f"x0_{xlog}", 1.0 if xlog else 0.0)
        y0 = cal_input("P1 Origin – y value", f"y0_{ylog}", 1.0 if ylog else 0.0)
        st.markdown("**P2 X-axis point**")
        note("Same horizontal line as P1, so its y equals P1's y.")
        x1 = cal_input("P2 X-axis point – x value", f"x1_{xlog}", 10.0 if xlog else 1.0)
        st.markdown("**P3 Y-axis point**")
        note("Same vertical line as P1, so its x equals P1's x.")
        y2 = cal_input("P3 Y-axis point – y value", f"y2_{ylog}", 10.0 if ylog else 1.0)
        c1, c2 = st.columns(2)
        c1.button("Undo last calibration point", on_click=cb_undo_cal, disabled=not ss.cal)
        c2.button("Restart calibration", on_click=cb_reset_cal, disabled=not ss.cal)

    st.header("4. Datasets")
    ss.active_idx = max(0, min(ss.active_idx, len(ss.datasets) - 1))
    for i, d in enumerate(ss.datasets):
        is_active = i == ss.active_idx
        n = len(d["points"])
        title = (
            f"{SYMBOLS[d['shape']]} {d['name']}: {n} point{'s' if n != 1 else ''}"
            + (" (active)" if is_active else "")
        )
        with st.expander(title, expanded=is_active):
            d["name"] = st.text_input("Dataset name", value=d["name"], key=f"name_{d['id']}")
            note(
                f"Marker: {SHAPES[d['shape']]} {SYMBOLS[d['shape']]}. "
                + ("This dataset receives new points." if is_active else "")
            )
            if not is_active:
                st.button(
                    "Add points to this dataset",
                    key=f"sel_{d['id']}",
                    on_click=cb_select_dataset,
                    args=(i,),
                )
            b1, b2 = st.columns(2)
            b1.button("Undo last point", key=f"undo_{d['id']}", on_click=cb_undo, args=(i,), disabled=not d["points"])
            b2.button("Remove all points", key=f"clr_{d['id']}", on_click=cb_clear_points, args=(i,), disabled=not d["points"])
            st.button("Delete dataset", key=f"del_{d['id']}", on_click=cb_delete_dataset, args=(i,))

    ds = ss.datasets[ss.active_idx]
    st.text_input("Name for a new dataset (optional)", key="new_ds_name")
    st.button("Add new dataset", on_click=cb_add_dataset)


# ----------------------------------------------------------------------------
# Digitizer tab
# ----------------------------------------------------------------------------
def legend_markdown():
    chips = []
    for i, d in enumerate(ss.datasets):
        chip = (
            f"<span style='background:#ffffff;color:{d['color']};border:1px solid #767676;"
            f"border-radius:4px;padding:0 6px;font-size:1.1em'>{SYMBOLS[d['shape']]}</span>"
        )
        n = len(d["points"])
        act = ", active" if i == ss.active_idx else ""
        chips.append(f"{chip} <b>{html.escape(d['name'])}</b> ({SHAPES[d['shape']]}, {n} point{'s' if n != 1 else ''}{act})")
    return "Legend: " + " &nbsp;·&nbsp; ".join(chips)


def build_csv(calib):
    """
    Layout required by the project description (one pair of columns per dataset):
      row 1: dataset names (name above the x column, blank above the y column)
      row 2: x-axis name, y-axis name, repeated for each dataset
      row 3+: the x and y values of each clicked point
    Datasets with fewer points leave blank cells at the bottom of their columns.
    """
    xl = (xlabel or "").strip() or "x"
    yl = (ylabel or "").strip() or "y"
    cols = []
    for i, d in enumerate(ss.datasets):
        name = d["name"].strip() or f"Dataset {i + 1}"
        vals = [calib.to_data(px, py) for px, py in d["points"]] if calib is not None else []
        cols.append((name, vals))
    n = max((len(v) for _, v in cols), default=0)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([c for name, _ in cols for c in (name, "")])
    w.writerow([c for _ in cols for c in (xl, yl)])
    for i in range(n):
        row = []
        for _, vals in cols:
            if i < len(vals):
                row += [f"{vals[i][0]:.8g}", f"{vals[i][1]:.8g}"]
            else:
                row += ["", ""]
        w.writerow(row)
    return buf.getvalue()


def render_digitizer():
    img = ss.image
    if img is None:
        st.info("**Step 1 of 4 – Upload.** Choose an image in the sidebar, or press **Load example chart**.")
        return

    W, H = img.size
    xl, yl = (xlabel or "x"), (ylabel or "y")

    # --- Calibration object (if ready) ---
    cal_error = validate_calibration(x0, y0, x1, y2, xlog, ylog)
    calib = None
    if len(ss.cal) == 3 and cal_error is None:
        c = Calibration(ss.cal, x0, y0, x1, y2, xlog, ylog)
        if c.ok:
            calib = c
        else:
            cal_error = (
                "P1, P2 and P3 lie on one straight line. Choose 'Restart calibration' in the "
                "sidebar and select three points that form a corner (an L shape)."
            )
    total = sum(len(d["points"]) for d in ss.datasets)

    # --- The one instruction that matters right now ---
    guides_on = ss.is_example and ss.show_guides
    hint = " Follow the dashed ring." if guides_on else ""
    if len(ss.cal) < 3:
        n = len(ss.cal)
        st.info(
            f"**Step 2 of 4 – Calibrate.** Select **{CAL_NAME[n]} ({CAL_ROLE[n]})** on the image. "
            f"{n} of 3 selected.{hint}"
        )
    elif cal_error:
        st.error(f"Calibration problem: {cal_error}")
    elif total == 0:
        st.success(
            f"**Step 3 of 4 – Add points.** Calibration is done. Select points on the curve; "
            f"they go to **{ds['name']}**.{hint}"
        )
    else:
        st.success(
            f"**Step 4 of 4 – Download** when you are done, or keep adding points to **{ds['name']}**."
        )

    # --- One compact toolbar: magnifier + zoom + labels ---
    t1, t2, t3, t4 = st.columns([1.1, 1.2, 1.5, 1.2])
    t1.button(
        "Turn magnifier off" if ss.lens_on else "Turn magnifier on",
        on_click=cb_toggle_lens,
        key="lens_btn",
    )
    mag = t2.select_slider(
        "Magnifier strength",
        options=[2, 3, 4, 5, 6, 8],
        value=4,
        format_func=lambda m: f"{m}×",
        key="lens_mag",
        disabled=not ss.lens_on,
    )
    zoom = t3.slider("Zoom (1 = whole image)", min_value=1.0, max_value=10.0, step=0.5, key="zoom")
    with t4:
        show_nums = st.checkbox("Show point numbers", value=True, key="show_nums")
        if ss.is_example:
            st.checkbox("Show guide rings", key="show_guides")
    pan_x, pan_y = ss.pan_x, ss.pan_y
    if zoom > 1:
        p1, p2 = st.columns(2)
        pan_x = p1.slider("Move view left / right (%)", 0, 100, key="pan_x")
        pan_y = p2.slider("Move view up / down (%)", 0, 100, key="pan_y")

    status = (
        "Magnifier is <b>on</b>: the spot at the centre of the crosshair is the spot you select."
        if ss.lens_on
        else "Magnifier is <b>off</b>. Turn it on for a round lens that follows the pointer."
    )
    note(f"{status} &nbsp;|&nbsp; {html.escape(ss.file_name or 'Uploaded image')}, {W} × {H} px, zoom {zoom:g}×")

    # --- View geometry ---
    crop_w, crop_h = W / zoom, H / zoom
    left = int(round((W - crop_w) * pan_x / 100))
    top = int(round((H - crop_h) * pan_y / 100))
    right = min(W, left + int(round(crop_w)))
    bottom = min(H, top + int(round(crop_h)))
    cw, ch = right - left, bottom - top
    data_url, vs = view_data_url(img, (left, top, right, bottom))

    def to_view(px, py):
        return float((px - left) * vs), float((py - top) * vs)

    # --- Markers sent to the canvas ---
    markers = []
    for d in ss.datasets:
        for idx, (px, py) in enumerate(d["points"], start=1):
            vx, vy = to_view(px, py)
            markers.append({"x": vx, "y": vy, "n": idx, "color": d["color"], "shape": SHAPES[d["shape"]]})
    cal_vals = [f"({x0:g}, {y0:g})", f"({x1:g}, {y0:g})", f"({x0:g}, {y2:g})"]
    cal_marks = []
    for i, (px, py) in enumerate(ss.cal):
        vx, vy = to_view(px, py)
        cal_marks.append({"x": vx, "y": vy, "label": f"{CAL_NAME[i]} {cal_vals[i]}"})

    guides = []
    if guides_on:
        if len(ss.cal) < 3:
            for i in range(len(ss.cal), 3):
                gx, gy = to_view(*EX_CAL[i])
                guides.append({"x": gx, "y": gy, "label": f"{CAL_NAME[i]} here {EX_CAL_TXT[i]}"})
        elif calib is not None:
            for n in range(len(ds["points"]) + 1, len(EX_POINTS) + 1):
                wk, val = EX_POINTS[n - 1]
                gx, gy = to_view(*ex_px(wk, val))
                guides.append({"x": gx, "y": gy, "label": f"Point {n} ({wk}, {val:g})"})

    aria = (
        f"Graph image, {W} by {H} pixels, zoom {zoom:g}x. {len(ss.cal)} of 3 calibration points set. "
        + " ".join(f"{d['name']}: {len(d['points'])} points." for d in ss.datasets)
    )

    res = get_lens_component()(
        image=data_url,
        display_w=DISPLAY_W,
        lens_on=bool(ss.lens_on),
        mag=float(mag),
        lens_size=LENS_SIZE,
        markers=markers,
        cal=cal_marks,
        guides=guides,
        show_numbers=bool(show_nums),
        left=float(left),
        top=float(top),
        scale=float(vs),
        calib=calib.to_json() if calib is not None else None,
        xlabel=xl,
        ylabel=yl,
        aria=aria,
        key="digitizer_canvas",
        default=None,
    )

    # --- Handle a selection on the image ---
    if isinstance(res, dict) and res.get("t") != ss.last_t:
        ss.last_t = res.get("t")
        ox = left + float(res["fx"]) * cw
        oy = top + float(res["fy"]) * ch
        if len(ss.cal) < 3:
            ss.cal.append((ox, oy))
            bump()
            st.rerun()
        elif calib is not None:
            ds["points"].append((ox, oy))
            bump()
            st.rerun()
        else:
            st.warning("Fix the calibration problem described above before adding points.")

    st.markdown(legend_markdown(), unsafe_allow_html=True)
    if ss.is_example:
        st.markdown(example_credit_md())

    # --- Data table (live, editable) + download ---
    st.subheader(f"Data: {ds['name']}")
    if calib is None:
        st.write("Finish calibration to see data values here.")
    else:
        note("Point numbers match the numbers on the image. Edit a value, add a row or delete a row and the markers update.")
        pts = [calib.to_data(px, py) for px, py in ds["points"]]
        arr = np.array(pts, dtype=float).reshape(-1, 2)
        df = pd.DataFrame({"n": np.arange(1, len(arr) + 1, dtype=float), "x": arr[:, 0], "y": arr[:, 1]})
        edited = st.data_editor(
            df,
            num_rows="dynamic",
            disabled=["n"],
            hide_index=True,
            key=f"ed_{ds['id']}_{ss.nclicks}",
            column_config={
                "n": st.column_config.NumberColumn("Point #", format="%d"),
                "x": st.column_config.NumberColumn(xl, format="%.6g"),
                "y": st.column_config.NumberColumn(yl, format="%.6g"),
            },
        )
        base = df[["x", "y"]]
        clean = edited[["x", "y"]].dropna()
        changed = clean.shape != base.shape or (
            len(base) > 0 and not np.allclose(clean.values, base.values, rtol=1e-9, atol=0)
        )
        if changed:
            new_px = []
            for x, y in clean.values:
                if (xlog and x <= 0) or (ylog and y <= 0):
                    continue  # not valid on a log axis
                new_px.append(calib.to_pixel(x, y))
            ds["points"] = new_px
            bump()
            st.rerun()

        # Several datasets: also show them side by side, laid out like the CSV file (read-only)
        with_points = [(i, d) for i, d in enumerate(ss.datasets) if d["points"]]
        if len(with_points) > 1:
            st.markdown("**All datasets, laid out like the CSV file** (read-only; edit them one at a time above)")
            cols = {}
            for i, d in with_points:
                vals = [calib.to_data(px, py) for px, py in d["points"]]
                cols[f"{i + 1}. {d['name']}: {xl}"] = pd.Series([v[0] for v in vals])
                cols[f"{i + 1}. {d['name']}: {yl}"] = pd.Series([v[1] for v in vals])
            st.dataframe(pd.DataFrame(cols), hide_index=True)

    st.download_button(
        "Download CSV file",
        data=build_csv(calib),
        file_name="digitized_data.csv",
        mime="text/csv",
        disabled=(calib is None or total == 0),
    )
    if calib is None or total == 0:
        note("Available once calibration is complete and at least one point exists.")

    # --- Everything optional lives in one collapsed section ---
    with st.expander("More tools: calibration details and typing points"):
        st.markdown("#### Calibration details")
        pixel_txt = [
            f"column {ss.cal[i][0]:.0f}, row {ss.cal[i][1]:.0f}" if i < len(ss.cal) else "not selected yet"
            for i in range(3)
        ]
        cal_df = pd.DataFrame(
            {
                "Point": CAL_NAME,
                "Role": CAL_ROLE,
                "Selected at (image pixels)": pixel_txt,
                f"Typed value ({xl}, {yl})": cal_vals,
            }
        )
        st.table(cal_df.set_index("Point"))

        st.markdown("#### Set a calibration point by pixel position")
        note("Column counts from the left edge of the original image, row from the top edge. Set P1, then P2, then P3.")
        kp = st.selectbox(
            "Calibration point",
            [1, 2, 3],
            format_func=lambda n: f"{CAL_NAME[n - 1]}: {CAL_ROLE[n - 1]}",
            key="kb_cal_pt",
        )
        kx = st.number_input(f"Pixel column (0 to {W - 1})", min_value=0, max_value=W - 1, value=0, step=1, key="kb_px")
        ky = st.number_input(f"Pixel row (0 to {H - 1})", min_value=0, max_value=H - 1, value=0, step=1, key="kb_py")
        if st.button("Set this calibration point", key="kb_set_cal"):
            i = kp - 1
            if i < len(ss.cal):
                ss.cal[i] = (float(kx), float(ky))
                bump()
                st.rerun()
            elif i == len(ss.cal):
                ss.cal.append((float(kx), float(ky)))
                bump()
                st.rerun()
            else:
                st.error(f"Set {CAL_NAME[len(ss.cal)]} first, then continue in order.")

        st.markdown("#### Add a data point by its values")
        nx = st.number_input(f"{xl} value", value=0.0, format="%g", key="kb_nx")
        ny = st.number_input(f"{yl} value", value=0.0, format="%g", key="kb_ny")
        if st.button("Add this point to the active dataset", key="kb_add"):
            if calib is None:
                st.error("Finish calibration first.")
            elif (xlog and nx <= 0) or (ylog and ny <= 0):
                st.error("Values must be greater than 0 on a log axis.")
            else:
                ds["points"].append(calib.to_pixel(nx, ny))
                bump()
                st.rerun()


# ----------------------------------------------------------------------------
# Help (collapsible, at the bottom of the page)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def example_guide_png():
    """The example chart annotated with P1-P3 and the seven data points to select."""
    base = Image.open(io.BytesIO(base64.b64decode(EXAMPLE_B64))).convert("RGB")
    S = 3
    img = base.resize((base.width * S, base.height * S), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()

    def tag(x, y, text, border, up=False):
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        w, h = r - l + 12, b - t + 10
        bx = x + 14
        by = y - 14 - h if up else y + 14
        if bx + w > img.width - 2:
            bx = x - 14 - w
        if by + h > img.height - 2:
            by = y - 14 - h
        if by < 2:
            by = y + 14
        d.rectangle([bx, by, bx + w, by + h], fill="white", outline=border, width=3)
        d.text((bx + 6 - l, by + 5 - t), text, fill="black", font=font)

    for name, (px, py), txt in zip(CAL_NAME, EX_CAL, EX_CAL_TXT):
        x, y = px * S, py * S
        for width, fill in ((7, "white"), (3, "black")):
            d.line([(x - 18, y), (x + 18, y)], fill=fill, width=width)
            d.line([(x, y - 18), (x, y + 18)], fill=fill, width=width)
        tag(x, y, f"{name} {txt}", "black")
    blue = PALETTE[0]
    for n, (wk, val) in enumerate(EX_POINTS, start=1):
        px, py = ex_px(wk, val)
        x, y = px * S, py * S
        for rad, fill in ((12, "white"), (9, "black"), (6, blue)):
            d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=fill)
        tag(x, y, str(n), blue, up=True)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def render_help():
    """Condensed help, collapsed by default, at the bottom of the page."""
    st.divider()
    with st.expander("Help and FAQ"):
        st.markdown(
            """
**Quick start**
1. Upload a graph image (sidebar, step 1), or press **Load example chart**.
2. Name the axes and choose Linear or Log (step 2).
3. Select **P1, P2, P3** on the image, then type their values (step 3).
4. Select points on the curve. **Add new dataset** gives you another line (step 4).
5. Press **Download CSV file** under the data table.

**Calibration**

| Point | Select it at | Type in the sidebar |
|---|---|---|
| **P1 Origin** | Any spot with known x and y, such as where the axes cross | x and y value |
| **P2 X-axis point** | Same horizontal line as P1, away from it | x value (y equals P1's) |
| **P3 Y-axis point** | Same vertical line as P1, away from it | y value (x equals P1's) |

Choose points far apart. Retype a value any time and the data updates. On a rotated scan, select the
points along the tilted axes; the tilt is corrected automatically. On a **log axis**, calibration and
table values must be greater than 0.

**Magnifier and zoom**
- **Turn magnifier on** shows a round lens with a crosshair. The spot at its centre is the spot selected.
- **Zoom** enlarges the whole image; sliders for moving the view appear when zoomed in.
- Mouse: aim and click. Touch: press, drag, lift. Keyboard: Tab to the image, arrow keys (Shift for
  bigger steps), Enter to select.
"""
        )

        st.markdown("**Example chart:** press **Load example chart**, then select the points below in order.")
        st.image(example_guide_png(), width=480)
        note("The example chart with P1, P2 and P3 for calibration, then data points 1 to 7.")
        st.table(
            pd.DataFrame(
                {
                    "Point #": list(range(1, len(EX_POINTS) + 1)),
                    "Week should be about": [wk for wk, _ in EX_POINTS],
                    "Savings should be about": [val for _, val in EX_POINTS],
                }
            ).set_index("Point #")
        )
        st.markdown(
            "P1 is where the two axis lines cross, P2 is where the week 7 gridline meets the x-axis, and P3 is "
            "where the 175 gridline meets the y-axis. Point 1 sits between the 0 and 25 gridlines, so its "
            "value is judged from its position."
        )
        st.markdown(example_credit_md())

        st.markdown(
            """
**FAQ**
- **Download is greyed out.** It needs finished calibration (P1–P3 selected, valid values typed) and at least one point.
- **Values look wrong.** Check the typed calibration values, the Linear/Log choice, and that P2 and P3 sit on the same
  horizontal and vertical lines as P1. Restart calibration and use the magnifier.
- **I selected the wrong spot.** Use *Undo last calibration point* or *Undo last point*, or edit or delete the table row.
- **Several lines?** Press *Add new dataset*. Open a dataset's section and press *Add points to this dataset* to switch to it.
- **Is my work saved?** Only for this browser session. Download your CSV before you leave.
- **File types?** PNG, JPG, GIF, TIFF and BMP, in colour or greyscale. Multi-page files use the first page.
- **CSV layout:**
"""
        )
        st.code(
            "Dataset 1,,Dataset 2,\nWeek,Savings ($),Week,Savings ($)\n1,12.5,1,20\n2,50,2,35",
            language="text",
        )

        st.markdown(
            """
**Accessibility** (WCAG 2.2 AA where the app controls it)
- Colour is never the only cue: datasets also differ by marker shape and appear in a text legend.
- Dataset colours have at least 3:1 contrast on white; markers have white and black outlines; helper text is full contrast.
- Every control has a visible label. All controls work by keyboard, including the image (Tab, arrow keys, Enter), and
  *More tools* has typed-number alternatives.
- Known limits: Streamlit's own widgets set some accessibility behaviour, and a screen reader hears a summary of the graph
  image, not its visual content. Please report any barrier to the course instructor.
"""
        )


# ----------------------------------------------------------------------------
# Page layout: ONE page (no tabs, no extra pages). Tutorial panel appears on top when active.
# ----------------------------------------------------------------------------
if ss.tut_on:
    render_tutorial()
render_digitizer()
render_help()
