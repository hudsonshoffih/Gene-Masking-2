import matplotlib.pyplot as plt

def plot_slot_intensity(values):
    plt.figure(figsize=(6,4))
    plt.plot(range(1, len(values)+1), values, marker='o')
    
    for i, v in enumerate(values):
        plt.text(i+1, v+0.3, f"{v:.1f}", ha='center')

    plt.xlabel("Slot index")
    plt.ylabel("Mean a (Lab)")
    plt.title("Slot mean 'a' (Lab) — higher usually = purple")
    plt.grid(True)

    plt.savefig("output/intensity_plot.png")
    plt.show()
