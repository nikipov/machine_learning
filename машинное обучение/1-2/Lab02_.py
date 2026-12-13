import numpy as np, pandas as pd, matplotlib.pyplot as plt

# Вариант 12
# y = 0.01 * tan(x1) * x2**2
x1, x2 = np.meshgrid(np.linspace(0.01, 1.4, 25), np.linspace(0, 3, 25))
df = pd.DataFrame({'x1': x1.ravel(), 'x2': x2.ravel()})
df['y'] = 0.01 * np.tan(df.x1) * df.x2 ** 2
df.to_csv('data.csv', index=False)

df = pd.read_csv('data.csv')
c1, c2 = df.x1.unique()[12], df.x2.unique()[12]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
df[df.x2 == c2].plot(x='x1', y='y', style='o-', ax=ax[0], title=f'y(x1), x2={c2:.2f}')
df[df.x1 == c1].plot(x='x2', y='y', style='o-', ax=ax[1], title=f'y(x2), x1={c1:.2f}')

print(df.agg(['mean', 'min', 'max']))

df[(df.x1 < df.x1.mean()) | (df.x2 < df.x2.mean())].to_csv('filtered.csv', index=False)

ax3 = plt.figure().add_subplot(projection='3d')
ax3.plot_surface(x1, x2, df.y.values.reshape(x1.shape), cmap='viridis')
ax3.set_xlabel('x1'); ax3.set_ylabel('x2'); ax3.set_zlabel('y')
plt.show()