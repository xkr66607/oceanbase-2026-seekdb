/*
 * Copyright (c) 2025 OceanBase.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Standalone regression target: g++ -std=c++17 -Isrc this_file.cpp -o test_file_scan_utils
#include "sql/engine/basic/file_reader.h"
#include "sql/engine/basic/file_csv_writer.h"
#include <cassert>
#include <fstream>
#include <iostream>
#include <random>
using namespace oceanbase::sql::file_sql;
static void put(const std::string &p,const std::string &s){std::ofstream f(p,std::ios::binary);f<<s;}
int main(int argc,char **argv){
  char dir[]="/tmp/file-sql-test-XXXXXX";assert(mkdtemp(dir));std::string root=dir;
  Options o;o.format="csv";o.path=root+"/input.csv";
  put(o.path,"id,id,score,day,created,note,empty\r\n1,2,1.5,2024-02-29,2024-02-29T12:00:00,\"hello,\r\nworld\",\"\"\r\n2,3,2,,,\"say \"\"hi\"\"\",\r\n");
  Reader r;assert(r.open(o,root));assert(r.columns.size()==7);assert(r.columns[1].name=="id__2");assert(r.columns[2].type==REAL);assert(r.columns[3].type==DATE);assert(r.columns[4].type==DATETIME);
  std::vector<Cell> row;assert(r.next(row));assert(row[5].text=="hello,\nworld"&&!row[6].null);assert(r.next(row));assert(row[3].null&&row[6].null);assert(!r.next(row)&&r.error.empty());assert(r.rewind()&&r.next(row));
  auto old=r.options;put(o.path,"id\n7\n");assert(!r.next(row)&&!r.error.empty());Reader stale;assert(!stale.open(old,root));
  assert(!r.open(o,root+"/wrong"));assert(!r.open(o,""));
  put(root+"/bad.csv","a,b\n1\n");o.path=root+"/bad.csv";assert(!r.open(o,root));
  put(root+"/quote.csv","a\n\"unterminated\n");o.path=root+"/quote.csv";assert(!r.open(o,root));
  o.path=root+"/json.jsonl";o.format="json";put(o.path,"{\"id\":1,\"name\":\"\\u4e2d\\u6587\"}\n{\"id\":2,\"score\":3.5}\n");assert(r.open(o,root));assert(r.columns.size()==3);assert(r.next(row));assert(r.next(row));assert(!r.next(row)&&r.error.empty());assert(r.rewind()&&r.next(row));
  put(o.path,"{\"a\":[1]}\n");assert(!r.open(o,root));put(o.path,"{\"a\":1,\"a\":2}\n");assert(!r.open(o,root));put(o.path,"{\"a\":\"\\ud800\"}\n");assert(!r.open(o,root));
  Cell c;c.null=false;c.text="9223372036854775807";assert(infer(c)==INTEGER);c.text="9223372036854775808";assert(infer(c)==TEXT);c.text="2023-02-29";assert(infer(c)==TEXT);c.text="2024-02-29";assert(infer(c)==DATE);c.text="1e309";assert(infer(c)==TEXT);assert(widen(INTEGER,REAL)==REAL);assert(widen(BOOL,INTEGER)==TEXT);
  assert(symlink("/etc/passwd",(root+"/escape").c_str())==0);o.path=root+"/escape";o.format="csv";assert(!r.open(o,root));
  Options out;out.path=root+"/out.csv";out.names={"id","text","missing"};out.nullstr="NULL";
  {CsvWriter w;assert(w.open(out,root));Cell a,b,n;a.null=false;a.text="7";b.null=false;b.text="x,\"y\"\n";assert(w.write({a,b,n}));assert(w.commit());}
  {CsvWriter w;assert(!w.open(out,root));}
  o=out;o.format="csv";assert(r.open(o,root)&&r.next(row));assert(row[0].text=="7"&&row[1].text=="x,\"y\"\n"&&row[2].null);
  out.path=root+"/aborted.csv";{CsvWriter w;assert(w.open(out,root));}assert(access(out.path.c_str(),F_OK)!=0);
  o.format="glob";o.path=root+"/*.csv";assert(r.open(o,root));int count=0;while(r.next(row))++count;assert(count>=4);o.path="/etc/*";assert(!r.open(o,root));
  if(argc>1){o=Options{};o.format="parquet";o.path=argv[1];assert(r.open(o,"/"));int64_t sum=0;count=0;while(r.next(row)){assert(row.size()==1);sum+=strtoll(row[0].text.c_str(),nullptr,10);++count;}if(!r.error.empty())std::cerr<<r.error<<std::endl;assert(r.error.empty());assert(count==7&&sum==21);assert(r.rewind());assert(r.next(row));}
  std::mt19937 random(2026);
  for(int i=0;i<500;++i){std::string bytes;size_t n=random()%512;for(size_t j=0;j<n;++j)bytes+=char(random()%256);o=Options{};o.path=root+"/fuzz";o.format=i%3==0?"parquet":i%3==1?"json":"csv";put(o.path,bytes);Reader fuzz;if(fuzz.open(o,root)){int rows=0;while(fuzz.next(row))assert(++rows<1024);}}
  std::cout<<"PASS: CSV, JSONL, type boundaries, rescan, mutation, path isolation, glob, atomic COPY, Parquet fixture and 500 malformed-input cases\n";
}
