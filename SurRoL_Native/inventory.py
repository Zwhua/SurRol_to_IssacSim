from pathlib import Path
import ast,json
D=Path(__file__).resolve().parent
base=D.parent/'毕业设计/SurRoL_code/Benchmark/state_based'
rows=[]
for call in ast.walk(ast.parse((base/'surrol/gym/__init__.py').read_text())):
 if not isinstance(call,ast.Call) or getattr(call.func,'id',None)!='register':continue
 fields={k.arg:ast.literal_eval(k.value) for k in call.keywords}
 mod,name=fields['entry_point'].split(':')
 path=base/(mod.replace('.','/')+'.py')
 fields['source_exists']=path.exists()
 if path.exists():
  try:tree=ast.parse(path.read_text())
  except SyntaxError:fields['error']='SyntaxError';rows.append(fields);continue
  fields['classes']=[n.name for n in tree.body if isinstance(n,ast.ClassDef)]
  fields['imports']=[n.module for n in tree.body if isinstance(n,ast.ImportFrom)]
  fields['urdf']=[n.s for n in ast.walk(tree) if isinstance(n,ast.Str) and '.urdf' in n.s]
 print(fields['id'],fields['max_episode_steps'],fields.get('classes'),fields.get('urdf',[])[:3])
 rows.append(fields)
(D/'registry.json').write_text(json.dumps(rows,indent=1))
