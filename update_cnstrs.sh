cd data/prmt/knowledge/cnstrs

python convert_constraints.py constraints.owl --create-ltl --overwrite
python convert_constraints.py constraints.owl -t narration -f string -o ../
python convert_constraints.py constraints.owl --tasks -f string -o ../tasks
python convert_constraints.py constraints.owl -t syntax -s lola -f json_list -o ./

cd ../../../../