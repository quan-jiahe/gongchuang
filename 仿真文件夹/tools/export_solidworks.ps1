[CmdletBinding()]
param(
 [Parameter(Mandatory=$true)][string]$Assembly,
 [string]$OutDir=(Join-Path ([Environment]::GetFolderPath('Desktop')) 'B3_Private_CAD'),
 [string]$Interop=''
)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $OutDir){throw 'Output exists. Please select a new folder.'}
if(Get-Process SLDWORKS -ErrorAction SilentlyContinue){throw 'Close SolidWorks before starting this isolated read-only export.'}
$Assembly=(Resolve-Path -LiteralPath $Assembly).Path
if([IO.Path]::GetExtension($Assembly) -ine '.SLDASM'){throw 'Expected .SLDASM'}
if(!$Interop){
 $id=(Get-ItemProperty 'Registry::HKEY_CLASSES_ROOT\SldWorks.Application\CLSID').'(default)'
 $server=(Get-ItemProperty "Registry::HKEY_CLASSES_ROOT\CLSID\$id\LocalServer32").'(default)'
 $exe=($server -replace '^"([^"]*)".*','$1')
 $Interop=Join-Path (Split-Path -Parent $exe) 'SolidWorks.Interop.sldworks.dll'
}
$path=(Resolve-Path -LiteralPath $Interop).Path
[void][System.Reflection.Assembly]::LoadFrom($path)
Add-Type -ReferencedAssemblies $path -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using SolidWorks.Interop.sldworks;
public static class ReadSolid {
 public static void Check(string file,string dest){
  ISldWorks sw=(ISldWorks)new SldWorksClass();
  Console.WriteLine("PID="+sw.GetProcessID()+" documents="+sw.GetDocumentCount());
  if(sw.GetDocumentCount()!=0||sw.Visible)return;
  ModelDoc2 doc=null;
  try{
   sw.DocumentVisible(false,2);sw.DocumentVisible(false,1);
   int err=0,warn=0;
   doc=sw.OpenDoc6(file,2,3,"",ref err,ref warn);
   Console.WriteLine("OpenDoc errors="+err+" warnings="+warn);
   if(doc==null)return;
   int idx=0;
   System.IO.Directory.CreateDirectory(dest);
   using(var manifest=new System.IO.StreamWriter(System.IO.Path.Combine(dest,"assembly.tsv"),false,new System.Text.UTF8Encoding(false))){
    manifest.WriteLine("id\tname\ttriangles\tminX\tminY\tminZ\tmaxX\tmaxY\tmaxZ");
    foreach(Component2 co in (object[])((IAssemblyDoc)doc).GetComponents(false)){
     string name=co.Name2;
     try{
      var md=co.GetModelDoc2();
      var part=md as IPartDoc;
      if(part==null){ Console.WriteLine("No part: "+name+" state="+co.GetSuppression());continue;}
      var tr=(double[])co.Transform2.ArrayData;
      var verts=part.GetTessTriangles(true) as float[];
      if(verts==null||verts.Length<9){Console.WriteLine("Empty mesh "+name);continue;}
      string id="part"+(++idx).ToString("D3");
      double[] lo={1e9,1e9,1e9},hi={-1e9,-1e9,-1e9};
      using(var wr=new System.IO.BinaryWriter(System.IO.File.Open(System.IO.Path.Combine(dest,id+".stl"),System.IO.FileMode.CreateNew))){
       wr.Write(new byte[80]);wr.Write(verts.Length/9);
       for(int i=0;i<verts.Length;i+=9){
        wr.Write(0f);wr.Write(0f);wr.Write(0f);
        for(int j=i;j<i+9;j+=3){
         for(int k=0;k<3;k++){
          double val=(tr[9+k]+tr[12]*(verts[j]*tr[k]+verts[j+1]*tr[3+k]+verts[j+2]*tr[6+k]))*1000;
          lo[k]=Math.Min(lo[k],val);hi[k]=Math.Max(hi[k],val);wr.Write((float)val);
         }
        }
        wr.Write((ushort)0);
       }
      }
      var line=String.Format(System.Globalization.CultureInfo.InvariantCulture,"{0}\t{1}\t{2}\t{3:F3}\t{4:F3}\t{5:F3}\t{6:F3}\t{7:F3}\t{8:F3}",id,name,verts.Length/9,lo[0],lo[1],lo[2],hi[0],hi[1],hi[2]);
      manifest.WriteLine(line);Console.WriteLine(line);
     }catch(Exception e){Console.WriteLine("Part error "+name+" "+e.Message);}
    }
   }
  }finally{if(doc!=null)sw.CloseDoc(doc.GetTitle());sw.ExitApp();}
 }
}
'@
[ReadSolid]::Check($Assembly,$OutDir)

