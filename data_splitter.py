import splitfolders

# Veri setinin ana klasörü (color klasörü)
input_folder = "data/veri"

# Yeni bölünecek klasörlerin nereye kaydedileceği
output_folder = "data_final"

# Oranları belirliyoruz: Train: %70, Val: %15, Test: %15
splitfolders.ratio(input_folder, output=output_folder,
                   seed=1337, ratio=(.7, .15, .15),
                   group_prefix=None, move=False)