import pandas as pd
import matplotlib.pyplot as plt
import sys

functionIdx = 3
parallel = 0
files = []
dataFrames = []
if "-f" in sys.argv:
	i = sys.argv.index("-f")
	functionIdx = int(sys.argv[i+1])
if "-p" in sys.argv:
	parallel = 1 
for i in range(1, len(sys.argv)): # Argument Read
	if(".csv" in sys.argv[i]):
		files.append(sys.argv[i])
            
print(files)
for i in range(0, len(files)):
	fData = pd.read_csv(files[i])
	fData = fData[(fData["functionIdx"] == functionIdx) & (fData["parallel"] == parallel)]
	fData = fData.groupby(["blockSize"]).median()
	dataFrames.append(fData)

plt.style.use("dark_background")
for df in dataFrames:
	print("---")
	print(df["time"])
	plt.plot(df["time"])

plt.style.use('dark_background')
plt.xticks((8,16,32,48,64,96,128,192,256,320,384,448,512,576,640,768,896,1024))
plt.show()

